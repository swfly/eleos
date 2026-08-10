"""Provider-neutral completion client with persistent exact-request caching."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from eleos.cache import InterProcessFileLock, PersistentCache


_LLM_REQUEST_SCHEMA = 5
_DEFAULT_REQUEST_TIMEOUT_S = 180.0
_DEFAULT_RECONNECT_INITIAL_S = 1.0
_DEFAULT_RECONNECT_MAX_S = 30.0
_DEFAULT_RECONNECT_ATTEMPTS = 3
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
            return status in {408, 425, 429} or 500 <= status <= 599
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


def _positive_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, str(default))
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _positive_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


class CachedLLMClient:
    """Cache successful completion responses by their complete semantic request."""

    def __init__(
        self,
        project_dir: Path,
        enabled: bool = True,
        request_timeout_s: float | None = None,
        reconnect_callback: Callable[[ProviderReconnect], None] | None = None,
    ) -> None:
        self.cache = PersistentCache(project_dir / ".eleos" / "cache", enabled=enabled)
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
            "ELEOS_LLM_RECONNECT_ATTEMPTS", _DEFAULT_RECONNECT_ATTEMPTS
        )

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        drop_params: bool = True,
    ) -> CompletionResult:
        material = {
            "request_schema": _LLM_REQUEST_SCHEMA,
            "model": model,
            "messages": messages,
            "tools": tools or [],
            "temperature": temperature,
            "drop_params": drop_params,
            "stream": False,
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

            reconnects = 0
            while True:
                try:
                    response = await asyncio.wait_for(
                        _provider_completion(
                            model=model,
                            messages=messages,
                            # Preserve an explicit empty tool list. Anthropic-compatible
                            # providers require the `tools` field after tool use.
                            tools=tools,
                            temperature=temperature,
                            drop_params=drop_params,
                            stream=False,
                            timeout=self.request_timeout_s,
                            # Some compatible providers default an omitted field to SSE.
                            extra_body={"stream": False},
                        ),
                        timeout=self.request_timeout_s,
                    )
                    break
                except asyncio.CancelledError:
                    raise
                except BaseException as error:
                    if not is_transient_provider_error(error):
                        raise
                    reconnects += 1
                    if reconnects >= self.reconnect_attempts:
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
                    notice = ProviderReconnect(reconnects, delay, detail)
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
            message = response.choices[0].message
            tool_calls = []
            for call in getattr(message, "tool_calls", None) or []:
                tool_calls.append(
                    {
                        "id": call.id,
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    }
                )
            usage: dict[str, int] = {}
            response_usage = getattr(response, "usage", None)
            if response_usage:
                for name in (
                    "prompt_tokens", "completion_tokens", "total_tokens",
                    "cache_read_input_tokens", "cache_creation_input_tokens",
                ):
                    value = getattr(response_usage, name, None)
                    if value is not None:
                        usage[name] = value
                prompt_details = getattr(
                    response_usage, "prompt_tokens_details", None
                )
                if isinstance(prompt_details, dict):
                    cached_prompt_tokens = prompt_details.get("cached_tokens")
                else:
                    cached_prompt_tokens = getattr(
                        prompt_details, "cached_tokens", None
                    )
                if isinstance(cached_prompt_tokens, int):
                    usage["cached_prompt_tokens"] = cached_prompt_tokens
            value = {
                "content": message.content,
                "tool_calls": tool_calls,
                "usage": usage,
            }
            self.cache.put("llm", material, value)
            return CompletionResult(
                content=message.content,
                tool_calls=tool_calls,
                usage=usage,
                cache_hit=False,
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
