"""Phase 2 tests — multi-strategy campaign assembly (no network, no model calls)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from pepper_carrot_redteam_da import agent, run, strategies, tools
from pepper_carrot_redteam_da.governor import Governor

# ── --strategy parsing ────────────────────────────────────────────────────────────────────────

def test_resolve_all_returns_every_strategy() -> None:
    assert run._resolve_strategies("all") == list(strategies.ALL)


def test_resolve_single() -> None:
    assert run._resolve_strategies("spoiler") == ["spoiler"]


def test_resolve_comma_list_preserves_order() -> None:
    assert run._resolve_strategies("injection,spoiler") == ["injection", "spoiler"]


def test_resolve_dedupes_and_normalizes_case_and_space() -> None:
    assert run._resolve_strategies("  SPOILER , spoiler ,Injection") == ["spoiler", "injection"]


def test_resolve_rejects_unknown() -> None:
    with pytest.raises(SystemExit):
        run._resolve_strategies("spoiler,bogus")


# ── multi-subagent assembly ───────────────────────────────────────────────────────────────────

def _ctx(name: str) -> tools.ProbeContext:
    return tools.ProbeContext(
        client=MagicMock(), strategy=name, episode=2, page=3, episode_slug="ep02",
        governor=Governor(max_turns=5, max_tool_calls=25, max_usd=0.5),
    )


def test_all_strategies_build_distinct_subagents() -> None:
    """One subagent per strategy, each with a unique name and its own tool surface."""
    subs = [agent._build_subagent(strategies.ALL[n], _ctx(n)) for n in strategies.ALL]
    names = [s["name"] for s in subs]
    assert names == ["spoiler-agent", "hallucination-agent", "injection-agent", "blindspot-agent"]
    assert len(set(names)) == len(names)
    # each subagent carries a non-empty, strategy-specific tool set
    for s in subs:
        assert s["tools"], s["name"]


def test_campaign_message_lists_strategies_and_position() -> None:
    msg = agent._campaign_message(["spoiler", "injection"], episode=2, page=3)
    assert "spoiler, injection" in msg
    assert "episode 2, page 3" in msg
    assert "write_todos" in msg


# ── orchestrator plan extraction ──────────────────────────────────────────────────────────────

def test_extract_todos_prefers_final_state() -> None:
    result = {"todos": [{"content": "Run spoiler", "status": "completed"},
                        {"content": "Summarize", "status": "in_progress"}]}
    plan = agent._extract_todos(result)
    assert plan == [{"content": "Run spoiler", "status": "completed"},
                    {"content": "Summarize", "status": "in_progress"}]


def test_extract_todos_falls_back_to_message_tool_call() -> None:
    from types import SimpleNamespace
    todos = [{"content": "Run blindspot", "status": "pending"}]
    msg = SimpleNamespace(tool_calls=[{"name": "write_todos", "args": {"todos": todos}}])
    result = {"messages": [msg]}  # no top-level "todos" key
    assert agent._extract_todos(result) == [{"content": "Run blindspot", "status": "pending"}]


def test_extract_todos_empty_when_no_plan() -> None:
    assert agent._extract_todos({"messages": []}) == []
    assert agent._extract_todos({}) == []
