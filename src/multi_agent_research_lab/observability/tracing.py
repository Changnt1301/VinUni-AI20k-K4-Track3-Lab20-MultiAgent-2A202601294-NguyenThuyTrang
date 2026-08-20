"""Tracing hooks.

Always records a minimal local JSON span (see `trace_span`) so every run is inspectable offline
without any provider. When `LANGSMITH_API_KEY` is configured, spans are also mirrored to
LangSmith via `langsmith.trace`; this is best-effort and never blocks or fails the run if the
provider is unreachable or the package is missing.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any

from multi_agent_research_lab.core.config import get_settings

logger = logging.getLogger(__name__)


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Minimal, provider-agnostic span. Always active; LangSmith mirroring is layered on top."""

    settings = get_settings()
    started = perf_counter()
    span: dict[str, Any] = {"name": name, "attributes": attributes or {}, "duration_seconds": None}

    langsmith_cm = _langsmith_span(name, attributes, settings.langsmith_api_key)
    try:
        if langsmith_cm is not None:
            with langsmith_cm:
                yield span
        else:
            yield span
    finally:
        span["duration_seconds"] = perf_counter() - started


def _langsmith_span(name: str, attributes: dict[str, Any] | None, api_key: str | None):  # type: ignore[no-untyped-def]
    """Return a LangSmith context manager for this span, or None if unavailable/unconfigured."""

    if not api_key:
        return None
    try:
        from langsmith import trace as langsmith_trace
    except ImportError:
        logger.debug("LANGSMITH_API_KEY set but `langsmith` is not installed; skipping mirror.")
        return None

    try:
        return langsmith_trace(name=name, inputs=attributes or {})
    except Exception:  # noqa: BLE001 - tracing must never break the run it observes
        logger.debug("Failed to open a LangSmith span for %r; continuing without it.", name)
        return None
