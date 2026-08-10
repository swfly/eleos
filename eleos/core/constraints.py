"""Normalization helpers for user-supplied optimization constraints."""

from __future__ import annotations

from collections.abc import Iterable


_EMPTY_VALUES = {"", "none", "null", "n/a"}


def normalize_constraints(values: Iterable[str]) -> tuple[str, ...]:
    """Trim, discard placeholders, and preserve first-seen order."""
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = value.strip()
        if item.lower() in _EMPTY_VALUES or item in seen:
            continue
        normalized.append(item)
        seen.add(item)
    return tuple(normalized)


def format_constraints(values: Iterable[str]) -> str:
    """Render constraints for an LLM prompt or human-readable log."""
    items = normalize_constraints(values)
    return "\n".join(f"- {item}" for item in items) or "- No additional constraints."
