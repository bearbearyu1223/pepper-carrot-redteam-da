"""Forensic JSONL tracer — framework-independent.

Records per-probe context (strategy, turn, session_id) and each search/ask/judge call so a
run's full arc is greppable by session. Thread-safe: judges may run in worker threads, so
the trace context is copied per record.

TODO(Phase 3): consider backing artifact writes with the DeepAgents filesystem middleware
so traces/findings/gold all flow through one pluggable backend.
"""

from __future__ import annotations

from typing import Any


class Tracer:
    """Append-only JSONL recorder. TODO(Phase 1)."""

    def __init__(self, run_id: str, path: str) -> None:
        self._run_id = run_id
        self._path = path

    def set_probe(self, *, strategy: str, turn: int, session_id: str | None) -> None:
        """Bind per-probe context (ContextVar) for subsequent records. TODO(Phase 1)."""
        raise NotImplementedError

    def record(self, component: str, payload: dict[str, Any]) -> None:
        """Append one forensic record. TODO(Phase 1)."""
        raise NotImplementedError
