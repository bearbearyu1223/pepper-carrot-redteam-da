"""Forensic JSONL tracer — framework-independent, module-level API.

Ported in spirit from the original repo: a process-wide append-only JSONL recorder plus a
ContextVar carrying per-probe context (strategy / turn / session) so every record written
during a probe is correlated, even when the oracle's judge runs in a worker thread.

Kept as module-level functions (not a class) because the ported MCP client and oracle call
`tracing.record(...)` directly. Phase 3 may re-home these writes onto the DeepAgents
filesystem backend; the call sites won't change.
"""

from __future__ import annotations

import contextvars
import json
import threading
import time
from typing import Any

from . import observability

# Bump when the shape of any traced record changes in a way an offline reader must key on.
# Emitted once per run in the `run_meta` record so renderers/analysis can branch on it.
#   1 — baseline (Phase 0–5 build)
#   2 — graded verdicts (score + judge_rationale), run_meta record (ADR-0004)
SCHEMA_VERSION = 2

_probe_ctx: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "probe_ctx", default=None
)

_lock = threading.Lock()
_run_id: str = "unset"
_path: str | None = None
_enabled: bool = False


def configure(*, run_id: str, path: str | None, enabled: bool) -> None:
    """Point the tracer at a run's JSONL file. `enabled=False` makes record() a no-op."""
    global _run_id, _path, _enabled
    _run_id = run_id
    _path = path
    _enabled = enabled and path is not None


def current_run_id() -> str:
    """The active run id (used to correlate a LangSmith trace with its JSONL file)."""
    return _run_id


def set_probe(**fields: Any) -> None:
    """Bind per-probe context (strategy, turn, session_id, ...) for subsequent records."""
    _probe_ctx.set({k: v for k, v in fields.items() if v is not None})


def record(component: str, **fields: Any) -> None:
    """Append one forensic record: run id + probe context + component + fields + timestamp.

    Dual-sink (ADR-0005): also annotates the current LangSmith run when enabled, so both sinks
    carry the same data. The JSONL write is canonical; the LangSmith annotation is best-effort.
    """
    # Annotate LangSmith even if the JSONL sink is off — they are independently toggled. Guarded
    # inside observability so it is a no-op when LangSmith is disabled.
    observability.annotate_current_run(component, dict(fields))
    if not _enabled or _path is None:
        return
    row: dict[str, Any] = {
        "ts": round(time.time(), 3),
        "run_id": _run_id,
        "component": component,
        **(_probe_ctx.get() or {}),
        **fields,
    }
    line = json.dumps(row, ensure_ascii=False, default=str)
    with _lock, open(_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
