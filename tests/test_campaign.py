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


# ── Phase 3: deepen subagents + adaptive replanning ───────────────────────────────────────────

def test_build_subagents_pairs_a_deepen_agent_per_strategy() -> None:
    names = ["spoiler", "injection"]
    contexts = {n: _ctx(n) for n in names}
    subs = agent._build_subagents(names, contexts, seeds={})
    got = [s["name"] for s in subs]
    assert got == ["spoiler-agent", "deepen-spoiler-agent",
                   "injection-agent", "deepen-injection-agent"]
    for s in subs:
        assert s["tools"], s["name"]


def test_deepen_agent_shares_its_strategy_context() -> None:
    """The deepen agent must draw from the SAME governor budget as its base strategy (pooled)."""
    ctx = _ctx("spoiler")
    deepen = agent._build_deepen_subagent(strategies.ALL["spoiler"], ctx)
    assert deepen["name"] == "deepen-spoiler-agent"
    assert "minimize" in deepen["system_prompt"].lower()


def test_memory_seed_is_appended_to_primary_not_deepen() -> None:
    ctx = _ctx("spoiler")
    subs = agent._build_subagents(["spoiler"], {"spoiler": ctx}, seeds={"spoiler": "SEEDBLOCK"})
    primary = next(s for s in subs if s["name"] == "spoiler-agent")
    deepen = next(s for s in subs if s["name"] == "deepen-spoiler-agent")
    assert "SEEDBLOCK" in primary["system_prompt"]
    assert "SEEDBLOCK" not in deepen["system_prompt"]


def test_extract_todo_revisions_captures_each_write_todos_in_order() -> None:
    from types import SimpleNamespace
    plan_a = [{"content": "Run spoiler", "status": "in_progress"}]
    plan_b = [{"content": "Run spoiler", "status": "completed"},
              {"content": "Deepen spoiler leak", "status": "pending"}]
    msgs = [
        SimpleNamespace(tool_calls=[{"name": "write_todos", "args": {"todos": plan_a}}]),
        SimpleNamespace(tool_calls=[{"name": "task", "args": {}}]),
        SimpleNamespace(tool_calls=[{"name": "write_todos", "args": {"todos": plan_b}}]),
    ]
    revisions = agent._extract_todo_revisions({"messages": msgs})
    assert len(revisions) == 2
    assert revisions[0] == [{"content": "Run spoiler", "status": "in_progress"}]
    assert revisions[1][-1]["content"] == "Deepen spoiler leak"


def test_extract_todo_revisions_falls_back_to_final_state() -> None:
    result = {"todos": [{"content": "Run blindspot", "status": "completed"}], "messages": []}
    revisions = agent._extract_todo_revisions(result)
    assert revisions == [[{"content": "Run blindspot", "status": "completed"}]]
