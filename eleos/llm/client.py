"""Provider-neutral completion client with persistent exact-request caching."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from eleos.cache import InterProcessFileLock, PersistentCache


_LLM_REQUEST_SCHEMA = 8
_DEFAULT_REQUEST_TIMEOUT_S = 180.0
_DEFAULT_TOTAL_TIMEOUT_S = 1_800.0
_DEFAULT_RECONNECT_INITIAL_S = 1.0
_DEFAULT_RECONNECT_MAX_S = 30.0
_FIRST_CHUNK_TIMEOUT_MULTIPLIER = 1.5
_PROVIDER_IDENTITY_ENV = (
    "OPENAI_API_BASE",
    "OPENAI_BASE_URL",
    "LITELLM_API_BASE",
    "OPENAI_API_VERSION",
    "AZURE_API_BASE",
    "AZURE_API_VERSION",
    "AZURE_API_TYPE",
    "OPENAI_ORGANIZATION",
    "OPENAI_PROJECT",
)

_LOG = logging.getLogger(__name__)


async def _provider_completion(**kwargs: Any) -> Any:
    try:
        import litellm
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "LLM support requires the 'litellm' package. Install the project dependencies first."
        ) from error
    return await litellm.acompletion(**kwargs)


@dataclass(frozen=True)
class CompletionResult:
    content: str | None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    cache_hit: bool = False


@dataclass(frozen=True)
class ProviderReconnect:
    """One delayed retry after a transient provider failure."""

    attempt: int
    delay_s: float
    error: str
    first_chunk_timeout_s: float | None = None


@dataclass(frozen=True)
class ProviderRequestProgress:
    """One lifecycle transition for a provider POST attempt."""

    attempt: int
    stage: str
    elapsed_s: float
    streaming: bool | None = None


@dataclass(frozen=True)
class ProviderStreamProgress:
    """One parsed provider stream chunk observed by Eleos."""

    attempt: int
    chunk_count: int
    elapsed_s: float
    post_elapsed_s: float
    stream_elapsed_s: float


class InitialResponseTimeoutError(TimeoutError):
    """The provider produced no initial response before the adaptive deadline."""


class ProviderPostTimeoutError(InitialResponseTimeoutError):
    """The provider POST did not return a response object in time."""


class FirstChunkTimeoutError(InitialResponseTimeoutError):
    """An opened response stream did not produce its first chunk in time."""


class ProviderUnavailableError(ConnectionError):
    """A transient provider failure remained after one automatic retry burst."""

    def __init__(self, attempts: int, error: BaseException) -> None:
        self.attempts = attempts
        self.provider_error = error
        super().__init__(
            f"LLM provider remained unavailable after {attempts} attempts: "
            f"{type(error).__name__}: {error}"
        )


def _status_code(error: BaseException) -> int | None:
    for candidate in (error, getattr(error, "response", None)):
        value = getattr(candidate, "status_code", None)
        if isinstance(value, int):
            return value
    return None


def _error_chain(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def is_transient_provider_error(error: BaseException) -> bool:
    """Classify transport and retryable HTTP failures without provider coupling."""
    if isinstance(error, asyncio.CancelledError):
        return False
    for item in _error_chain(error):
        status = _status_code(item)
        if status is not None:
            if status == 429:
                detail = f"{getattr(item, 'code', '')} {item}".lower()
                return not any(
                    code in detail
                    for code in ("insufficient_quota", "billing_hard_limit_reached")
                )
            return status in {408, 425} or 500 <= status <= 599
        if isinstance(item, (ConnectionError, TimeoutError, OSError)):
            return True
        name = type(item).__name__.lower()
        message = str(item).lower()
        if any(marker in name for marker in (
            "authentication", "permission", "badrequest", "contextwindow",
            "invalidrequest", "notfound", "unprocessable",
        )):
            return False
        if any(marker in name for marker in (
            "connection", "timeout", "ratelimit", "serviceunavailable",
            "internalserver", "gateway",
        )):
            return True
        if any(marker in message for marker in (
            "connection error", "connection reset", "connection refused",
            "temporarily unavailable", "service unavailable", "timed out",
            "timeout", "rate limit", "too many requests", "bad gateway",
        )):
            return True
    return False


def is_unsupported_prompt_cache_breakpoint(error: BaseException) -> bool:
    """Recognize endpoints that reject OpenAI explicit cache breakpoints.

    Some OpenAI-compatible gateways mention ``prompt_cache_breakpoint``
    explicitly while others collapse rejected request-shape extensions into a
    generic HTTP 400 / BadRequestError (for example ``Upstream request
    failed``). Retrying once without explicit breakpoints preserves
    compatibility while still surfacing genuine 400 errors on the retry.
    """
    for item in _error_chain(error):
        text = str(item).lower()
        if "prompt_cache_breakpoint" in text and any(
            marker in text for marker in ("unsupported", "not support", "不支持")
        ):
            return True
        if _status_code(item) == 400 or "badrequest" in type(item).__name__.lower():
            return True
    return False


def _positive_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, str(default))
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _positive_env_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _openai_prompt_cache_request(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    explicit_breakpoints: bool = True,
) -> tuple[list[dict[str, Any]], str | None]:
    """Translate Eleos cache breakpoints to the OpenAI Chat Completions shape."""
    if not model.startswith(("openai/gpt-5.6", "openai/gpt-6")):
        return messages, None

    provider_messages = deepcopy(messages)
    first_breakpoint: str | None = None
    found_breakpoint = False
    for message in provider_messages:
        if message.pop("cache_control", None) is None:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if first_breakpoint is None:
            first_breakpoint = content
        if explicit_breakpoints:
            message["content"] = [{
                "type": "text",
                "text": content,
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }]
        found_breakpoint = True

    if not found_breakpoint or first_breakpoint is None:
        return provider_messages, None

    key_material = json.dumps({
        "model": model,
        "prefix": first_breakpoint,
        "tools": tools or [],
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    cache_key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
    return provider_messages, cache_key


class CachedLLMClient:
    """Cache successful completion responses by their complete semantic request."""

    def __init__(
        self,
        project_dir: Path,
        enabled: bool = True,
        request_timeout_s: float | None = None,
        reconnect_callback: Callable[[ProviderReconnect], None] | None = None,
        total_timeout_s: float | None = None,
        first_chunk_timeout_s: float | None = None,
        first_chunk_timeout_callback: Callable[[float], None] | None = None,
        request_callback: Callable[[ProviderRequestProgress], None] | None = None,
        stream_callback: Callable[[ProviderStreamProgress], None] | None = None,
        default_reconnect_attempts: int | None = None,
    ) -> None:
        self.cache = PersistentCache(project_dir / ".eleos" / "cache", enabled=enabled)
        self._openai_explicit_cache_breakpoints: bool | None = None
        if request_timeout_s is None:
            raw_timeout = os.environ.get(
                "ELEOS_LLM_TIMEOUT_S", str(_DEFAULT_REQUEST_TIMEOUT_S)
            )
            try:
                request_timeout_s = float(raw_timeout)
            except ValueError as error:
                raise ValueError("ELEOS_LLM_TIMEOUT_S must be a number") from error
        if request_timeout_s <= 0:
            raise ValueError("LLM request timeout must be positive")
        self.request_timeout_s = request_timeout_s
        if total_timeout_s is None:
            total_timeout_s = _positive_env_float(
                "ELEOS_LLM_TOTAL_TIMEOUT_S", _DEFAULT_TOTAL_TIMEOUT_S
            )
        if total_timeout_s <= 0:
            raise ValueError("LLM total timeout must be positive")
        self.total_timeout_s = total_timeout_s
        if first_chunk_timeout_s is None:
            first_chunk_timeout_s = request_timeout_s
        if first_chunk_timeout_s <= 0:
            raise ValueError("LLM first-chunk timeout must be positive")
        self.first_chunk_timeout_s = min(
            max(request_timeout_s, first_chunk_timeout_s), total_timeout_s
        )
        self.first_chunk_timeout_callback = first_chunk_timeout_callback
        self.request_callback = request_callback
        self.stream_callback = stream_callback
        self.reconnect_initial_s = _positive_env_float(
            "ELEOS_LLM_RECONNECT_INITIAL_S", _DEFAULT_RECONNECT_INITIAL_S
        )
        self.reconnect_max_s = _positive_env_float(
            "ELEOS_LLM_RECONNECT_MAX_S", _DEFAULT_RECONNECT_MAX_S
        )
        if self.reconnect_max_s < self.reconnect_initial_s:
            raise ValueError(
                "ELEOS_LLM_RECONNECT_MAX_S must be at least "
                "ELEOS_LLM_RECONNECT_INITIAL_S"
            )
        self.reconnect_callback = reconnect_callback
        self.reconnect_attempts = _positive_env_int(
            "ELEOS_LLM_RECONNECT_ATTEMPTS", default_reconnect_attempts
        )

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        drop_params: bool = True,
        reasoning_effort: str | None = None,
    ) -> CompletionResult:
        if reasoning_effort is not None:
            reasoning_effort = reasoning_effort.strip()
            if not reasoning_effort:
                raise ValueError("reasoning_effort cannot be empty")
        explicit_breakpoints = self._openai_explicit_cache_breakpoints is not False
        provider_messages, prompt_cache_key = _openai_prompt_cache_request(
            model,
            messages,
            tools,
            explicit_breakpoints=explicit_breakpoints,
        )
        material = {
            "request_schema": _LLM_REQUEST_SCHEMA,
            "model": model,
            "messages": provider_messages,
            "tools": tools or [],
            "temperature": temperature,
            "drop_params": drop_params,
            "reasoning_effort": reasoning_effort,
            "stream": True,
            "provider": {
                name: os.environ[name]
                for name in _PROVIDER_IDENTITY_ENV
                if name in os.environ
            },
        }
        cached = self.cache.peek("llm", material, validator=self._valid_cache_value)
        if cached is not None:
            counted = self.cache.get(
                "llm", material, validator=self._valid_cache_value
            )
            if counted is not None:
                return self._result_from_cache(counted)

        key = self.cache.make_key("llm", material)
        async with InterProcessFileLock(self.cache.entry_lock_path("llm", key)):
            cached = self.cache.get(
                "llm", material, validator=self._valid_cache_value
            )
            if cached is not None:
                return self._result_from_cache(cached)

            provider_request = {
                "model": model,
                "messages": provider_messages,
                # Preserve an explicit empty tool list. Anthropic-compatible
                # providers require the `tools` field after tool use.
                "tools": tools,
                "temperature": temperature,
                "drop_params": drop_params,
                "stream": True,
                "stream_options": {"include_usage": True},
                "timeout": self.first_chunk_timeout_s,
                # Some compatible providers ignore LiteLLM's top-level stream flag.
                "extra_body": {"stream": True},
            }
            if prompt_cache_key is not None:
                provider_request["prompt_cache_key"] = prompt_cache_key
            if prompt_cache_key is not None and explicit_breakpoints:
                provider_request["prompt_cache_options"] = {"mode": "implicit"}
            if reasoning_effort is not None:
                provider_request["reasoning_effort"] = reasoning_effort
                # LiteLLM drops top-level reasoning_effort for unknown compatible
                # model IDs when drop_params=True; mirror it in extra_body too.
                provider_request["extra_body"]["reasoning_effort"] = reasoning_effort

            reconnects = 0
            retried_without_breakpoints = False
            while True:
                try:
                    provider_request["timeout"] = self.first_chunk_timeout_s
                    content, tool_calls, usage = await self._complete_once(
                        provider_request,
                        attempt=reconnects + 1,
                    )
                    if retried_without_breakpoints:
                        self._openai_explicit_cache_breakpoints = False
                    break
                except asyncio.CancelledError:
                    raise
                except BaseException as error:
                    if (
                        explicit_breakpoints
                        and prompt_cache_key is not None
                        and is_unsupported_prompt_cache_breakpoint(error)
                    ):
                        retried_without_breakpoints = True
                        explicit_breakpoints = False
                        provider_messages, _ = _openai_prompt_cache_request(
                            model,
                            messages,
                            tools,
                            explicit_breakpoints=False,
                        )
                        provider_request["messages"] = provider_messages
                        provider_request.pop("prompt_cache_options", None)
                        continue
                    if not is_transient_provider_error(error):
                        raise
                    next_first_chunk_timeout_s = None
                    if isinstance(error, InitialResponseTimeoutError):
                        self._increase_first_chunk_timeout()
                        next_first_chunk_timeout_s = self.first_chunk_timeout_s
                    reconnects += 1
                    if (
                        self.reconnect_attempts is not None
                        and reconnects >= self.reconnect_attempts
                    ):
                        raise ProviderUnavailableError(
                            self.reconnect_attempts, error
                        ) from error
                    delay = min(
                        self.reconnect_max_s,
                        self.reconnect_initial_s * (2 ** min(reconnects - 1, 20)),
                    )
                    detail = (
                        f"{type(error).__name__}: {error}" if str(error)
                        else type(error).__name__
                    )
                    notice = ProviderReconnect(
                        reconnects,
                        delay,
                        detail,
                        next_first_chunk_timeout_s,
                    )
                    _LOG.warning(
                        "LLM provider unavailable; reconnecting in %.1fs (%s)",
                        delay,
                        detail,
                    )
                    if self.reconnect_callback is not None:
                        try:
                            self.reconnect_callback(notice)
                        except Exception:
                            pass
                    await asyncio.sleep(delay)
            value = {
                "content": content,
                "tool_calls": tool_calls,
                "usage": usage,
            }
            self.cache.put("llm", material, value)
            return CompletionResult(
                content=content,
                tool_calls=tool_calls,
                usage=usage,
                cache_hit=False,
            )

    async def _complete_once(
        self, provider_request: dict[str, Any], *, attempt: int = 1
    ) -> tuple[str | None, list[dict[str, Any]], dict[str, int]]:
        """Consume one provider attempt, bounding silence and total stream time."""
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        initial_timeout = min(self.first_chunk_timeout_s, self.total_timeout_s)
        self._notify_request_progress(ProviderRequestProgress(
            attempt=attempt,
            stage="post_started",
            elapsed_s=0.0,
        ))
        try:
            response = await asyncio.wait_for(
                _provider_completion(**provider_request), timeout=initial_timeout
            )
        except asyncio.TimeoutError as error:
            error_type = (
                ProviderPostTimeoutError
                if self.first_chunk_timeout_s < self.total_timeout_s
                else TimeoutError
            )
            raise error_type(
                "LLM provider POST did not return a response stream within "
                f"{initial_timeout:g}s"
            ) from error

        post_elapsed_s = loop.time() - started_at
        streaming = hasattr(response, "__aiter__")
        self._notify_request_progress(ProviderRequestProgress(
            attempt=attempt,
            stage="post_completed",
            elapsed_s=post_elapsed_s,
            streaming=streaming,
        ))
        remaining_s = self.total_timeout_s - post_elapsed_s
        if remaining_s <= 0:
            await self._close_stream(response)
            raise TimeoutError(
                f"LLM provider exceeded the {self.total_timeout_s:g}s total timeout"
            )
        if not streaming:
            return self._parse_complete_response(response)
        return await self._consume_stream(
            response,
            remaining_s,
            first_chunk_timeout_s=self.first_chunk_timeout_s,
            attempt=attempt,
            post_elapsed_s=post_elapsed_s,
        )

    async def _consume_stream(
        self,
        stream: Any,
        total_timeout_s: float,
        *,
        first_chunk_timeout_s: float,
        attempt: int = 1,
        post_elapsed_s: float = 0.0,
    ) -> tuple[str | None, list[dict[str, Any]], dict[str, int]]:
        content_parts: list[str] = []
        accumulated_calls: dict[int, dict[str, list[str]]] = {}
        usage: dict[str, int] = {}
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        iterator = stream.__aiter__()
        received_chunk = False
        chunk_count = 0
        try:
            while True:
                remaining_s = total_timeout_s - (loop.time() - started_at)
                if remaining_s <= 0:
                    raise TimeoutError(
                        f"LLM stream exceeded the {self.total_timeout_s:g}s total timeout"
                    )
                idle_timeout_s = (
                    self.request_timeout_s
                    if received_chunk else first_chunk_timeout_s
                )
                wait_s = min(idle_timeout_s, remaining_s)
                try:
                    chunk = await asyncio.wait_for(anext(iterator), timeout=wait_s)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError as error:
                    if remaining_s <= idle_timeout_s:
                        detail = (
                            f"LLM stream exceeded the {self.total_timeout_s:g}s "
                            "total timeout"
                        )
                    else:
                        detail = (
                            "LLM response stream produced no first chunk for "
                            f"{idle_timeout_s:g}s"
                            if not received_chunk else
                            "LLM response stream produced no further data for "
                            f"{idle_timeout_s:g}s"
                        )
                    error_type = (
                        FirstChunkTimeoutError
                        if not received_chunk and remaining_s > idle_timeout_s
                        else TimeoutError
                    )
                    raise error_type(detail) from error

                received_chunk = True
                chunk_count += 1
                if self.stream_callback is not None:
                    try:
                        self.stream_callback(ProviderStreamProgress(
                            attempt=attempt,
                            chunk_count=chunk_count,
                            elapsed_s=post_elapsed_s + loop.time() - started_at,
                            post_elapsed_s=post_elapsed_s,
                            stream_elapsed_s=loop.time() - started_at,
                        ))
                    except Exception:
                        _LOG.debug(
                            "LLM stream progress callback failed", exc_info=True
                        )

                chunk_usage = self._usage_from_response(chunk)
                if chunk_usage:
                    usage.update(chunk_usage)
                choices = self._field(chunk, "choices", []) or []
                if not choices:
                    continue
                delta = self._field(choices[0], "delta")
                if delta is None:
                    continue
                content = self._field(delta, "content")
                if isinstance(content, str):
                    content_parts.append(content)
                for position, call in enumerate(
                    self._field(delta, "tool_calls", []) or []
                ):
                    raw_index = self._field(call, "index")
                    index = raw_index if isinstance(raw_index, int) else position
                    parts = accumulated_calls.setdefault(index, {
                        "id": [], "name": [], "arguments": [],
                    })
                    self._append_fragment(parts["id"], self._field(call, "id"))
                    function = self._field(call, "function")
                    if function is not None:
                        self._append_fragment(
                            parts["name"], self._field(function, "name")
                        )
                        self._append_fragment(
                            parts["arguments"], self._field(function, "arguments")
                        )
        finally:
            await self._close_stream(stream)

        tool_calls = [
            {
                "id": "".join(parts["id"]),
                "name": "".join(parts["name"]),
                "arguments": "".join(parts["arguments"]),
            }
            for _index, parts in sorted(accumulated_calls.items())
        ]
        return "".join(content_parts) if content_parts else None, tool_calls, usage

    def _notify_request_progress(self, progress: ProviderRequestProgress) -> None:
        if self.request_callback is None:
            return
        try:
            self.request_callback(progress)
        except Exception:
            _LOG.debug("LLM request progress callback failed", exc_info=True)

    @classmethod
    def _parse_complete_response(
        cls, response: Any
    ) -> tuple[str | None, list[dict[str, Any]], dict[str, int]]:
        """Accept a complete response if a compatible provider ignores streaming."""
        choices = cls._field(response, "choices", []) or []
        if not choices:
            raise ValueError("LLM provider response contained no choices")
        message = cls._field(choices[0], "message")
        if message is None:
            raise ValueError("LLM provider response contained no message")
        tool_calls = []
        for call in cls._field(message, "tool_calls", []) or []:
            function = cls._field(call, "function")
            tool_calls.append({
                "id": cls._field(call, "id", ""),
                "name": cls._field(function, "name", ""),
                "arguments": cls._field(function, "arguments", ""),
            })
        content = cls._field(message, "content")
        return (
            content if isinstance(content, str) else None,
            tool_calls,
            cls._usage_from_response(response),
        )

    @classmethod
    def _usage_from_response(cls, response: Any) -> dict[str, int]:
        response_usage = cls._field(response, "usage")
        if not response_usage:
            return {}
        usage: dict[str, int] = {}
        for name in (
            "prompt_tokens", "completion_tokens", "total_tokens",
            "cache_read_input_tokens", "cache_creation_input_tokens",
        ):
            value = cls._field(response_usage, name)
            if isinstance(value, int):
                usage[name] = value
        prompt_details = cls._field(response_usage, "prompt_tokens_details")
        cached_prompt_tokens = cls._field(prompt_details, "cached_tokens")
        if isinstance(cached_prompt_tokens, int):
            usage["cached_prompt_tokens"] = cached_prompt_tokens
        return usage

    @staticmethod
    def _field(value: Any, name: str, default: Any = None) -> Any:
        if isinstance(value, dict):
            return value.get(name, default)
        return getattr(value, name, default)

    @staticmethod
    def _append_fragment(parts: list[str], fragment: Any) -> None:
        if isinstance(fragment, str) and fragment:
            parts.append(fragment)

    @staticmethod
    async def _close_stream(stream: Any) -> None:
        close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
        if close is None:
            return
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            _LOG.debug("Failed to close LLM response stream", exc_info=True)

    def _increase_first_chunk_timeout(self) -> None:
        increased = min(
            self.total_timeout_s,
            self.first_chunk_timeout_s * _FIRST_CHUNK_TIMEOUT_MULTIPLIER,
        )
        if increased <= self.first_chunk_timeout_s:
            return
        self.first_chunk_timeout_s = increased
        if self.first_chunk_timeout_callback is not None:
            try:
                self.first_chunk_timeout_callback(increased)
            except Exception:
                _LOG.warning(
                    "Failed to persist adaptive LLM first-chunk timeout",
                    exc_info=True,
                )

    @staticmethod
    def _valid_cache_value(value: object) -> bool:
        return (
            isinstance(value, dict)
            and (value.get("content") is None or isinstance(value.get("content"), str))
            and isinstance(value.get("tool_calls"), list)
            and isinstance(value.get("usage"), dict)
        )

    @staticmethod
    def _result_from_cache(cached: dict[str, Any]) -> CompletionResult:
        return CompletionResult(
            content=cached.get("content"),
            tool_calls=list(cached["tool_calls"]),
            usage=dict(cached["usage"]),
            cache_hit=True,
        )
