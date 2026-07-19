"""LangSmith observability (ADR-0005) — an additive, flag-gated layer over the JSONL tracer.

JSONL (tracing.py) stays canonical: renderers, Break-Rate math, and candidate gold read it, and it
works with no account or network. LangSmith is layered on top for interactive debugging of the
orchestrator -> subagent -> probe -> oracle -> reflection tree. Everything here is guarded: with
LangSmith off (the default) it is a strict no-op, and if the `langsmith` package is missing or a
call fails, we swallow the error so a run never breaks over observability.

Enablement is signalled by the `LANGSMITH_TRACING` env var (set by `enable()` from config/CLI), so
the raw-SDK oracle/translate clients can decide whether to wrap without importing config cycles.
Wrapping the Anthropic client does NOT expose any judge as an agent tool — ADR-0001 is unaffected.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def is_enabled() -> bool:
    """True when LangSmith tracing has been switched on for this process."""
    return os.environ.get("LANGSMITH_TRACING", "").lower() == "true"


def enable(*, api_key: str | None, project: str, endpoint: str | None, hide_io: bool) -> bool:
    """Turn LangSmith on by exporting its env vars (never overwriting a value already set).

    Returns whether it ended up enabled (needs both the switch and an API key). Idempotent.
    """
    if not api_key:
        logger.warning("LangSmith requested but no API key set — staying off")
        return False
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", api_key)
    os.environ.setdefault("LANGSMITH_PROJECT", project)
    if endpoint:
        os.environ.setdefault("LANGSMITH_ENDPOINT", endpoint)
    if hide_io:
        os.environ.setdefault("LANGSMITH_HIDE_INPUTS", "true")
        os.environ.setdefault("LANGSMITH_HIDE_OUTPUTS", "true")
    return is_enabled()


def wrap_if_enabled(client: Any) -> Any:
    """Wrap a raw Anthropic client so its calls nest in the LangSmith trace — or return it as-is.

    Used by the oracle and translate clients (raw SDK, so not auto-traced). No-op when disabled or
    when the wrapper import fails.
    """
    if not is_enabled():
        return client
    try:
        from langsmith.wrappers import wrap_anthropic
        return wrap_anthropic(client)
    except Exception as exc:  # missing package / version skew — degrade to the bare client
        logger.warning("wrap_anthropic unavailable (%s); continuing without it", exc)
        return client


def annotate_current_run(component: str, fields: dict[str, Any]) -> None:
    """Attach a JSONL record's fields to the current LangSmith run as metadata (dual-sink).

    Called from tracing.record on every write, so both sinks carry the same data. Fully guarded:
    no current run, disabled, or any error → silently does nothing.
    """
    if not is_enabled():
        return
    try:
        from langsmith import get_current_run_tree
        run = get_current_run_tree()
        if run is not None:
            run.metadata.setdefault(component, fields)
    except Exception:  # never let observability break a run
        pass
