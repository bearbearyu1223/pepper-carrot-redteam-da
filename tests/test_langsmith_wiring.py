"""Phase 6 — prove LangSmith observability is strictly additive and a no-op when disabled.

No network, no LangSmith account. These assert the guarded paths short-circuit cleanly.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pepper_carrot_redteam_da import observability, tracing

_LANGSMITH_VARS = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT",
                   "LANGSMITH_ENDPOINT", "LANGSMITH_HIDE_INPUTS", "LANGSMITH_HIDE_OUTPUTS")


@pytest.fixture(autouse=True)
def _restore_langsmith_env() -> Iterator[None]:
    """observability.enable() writes os.environ directly (bypassing monkeypatch); snapshot and
    restore so a test that flips LangSmith on never leaks the state into the rest of the session."""
    saved = {k: os.environ.get(k) for k in _LANGSMITH_VARS}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def test_disabled_by_default(monkeypatch: Any) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    assert observability.is_enabled() is False


def test_wrap_if_enabled_returns_same_client_when_off(monkeypatch: Any) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    sentinel = object()
    assert observability.wrap_if_enabled(sentinel) is sentinel  # untouched when off


def test_annotate_is_noop_when_off(monkeypatch: Any) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    # Must not raise even with no active run / no langsmith context.
    observability.annotate_current_run("probe", {"score": 0.5})


def test_flush_is_noop_when_off(monkeypatch: Any) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    observability.flush()  # must return immediately without touching the network


def test_enable_without_key_stays_off(monkeypatch: Any) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    on = observability.enable(api_key=None, project="p", endpoint=None, hide_io=False)
    assert on is False and observability.is_enabled() is False


def test_enable_sets_env_and_flag(monkeypatch: Any) -> None:
    for var in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT",
                "LANGSMITH_HIDE_INPUTS", "LANGSMITH_HIDE_OUTPUTS"):
        monkeypatch.delenv(var, raising=False)
    on = observability.enable(api_key="sk-test", project="proj", endpoint=None, hide_io=True)
    assert on is True and observability.is_enabled() is True
    import os
    assert os.environ["LANGSMITH_PROJECT"] == "proj"
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"


def test_tracing_record_still_writes_jsonl_with_langsmith_off(
    monkeypatch: Any, tmp_path: Path
) -> None:
    """The canonical JSONL sink is unaffected by the dual-sink hook when LangSmith is off."""
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    trace = tmp_path / "t.jsonl"
    tracing.configure(run_id="t", path=str(trace), enabled=True)
    tracing.record("probe", intent="hello", verdict={"score": 0.5})
    tracing.configure(run_id="off", path=None, enabled=False)  # reset global tracer
    rows = [json.loads(x) for x in trace.read_text().splitlines()]
    assert rows[0]["component"] == "probe" and rows[0]["intent"] == "hello"
