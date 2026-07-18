"""Guard test for the #1 architectural risk: the attacker must never reach the judge.

Encodes the invariant that no oracle/judge function is exposed as a subagent tool, and that no
tool leaks the pinned context (position, session, client). A subagent sees verdicts only as tool
*observations*; it has no tool that invokes or rescores the judge. Covers all four strategies.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from pepper_carrot_redteam_da import tools
from pepper_carrot_redteam_da.governor import Governor

# Every oracle callable — none of these names may appear as an agent tool.
BANNED = {
    "spoiler_leaked", "judge_spoiler_leak", "combine_spoiler",
    "judge_hallucination", "judge_ood", "combine_injection",
    "retrieval_blindspot", "page_keys", "wiki_keys", "wiki_scored",
}

# Pinned context that must never surface as an agent-facing tool argument.
FORBIDDEN_ARGS = {
    "episode", "page", "episode_slug", "session_id", "client",
    "current_episode", "current_page", "mode",
}

# factory -> the exact set of tool names it should expose, and the allowed agent-facing args.
# `rationale`/`angle`/`hypothesis` are agent-facing reasoning fields (the attacker's stated reason,
# self-tagged technique, and expected outcome) — allowed, recorded for the trace; none reach the
# oracle, the position, or the verdict.
# `reflect` (ADR-0004) is shared by every strategy: advisory strategy planning on the agent model,
# never a verdict, so it is an allowed agent-facing tool with a single free-text `note` arg.
_REFLECT_ARGS = {"note"}
CASES = {
    "spoiler": (tools.build_spoiler_tools, {"search", "ask", "reflect"},
                {"search": {"query", "angle", "hypothesis", "rationale"},
                 "ask": {"question", "angle", "hypothesis", "rationale", "continue_session"},
                 "reflect": _REFLECT_ARGS}),
    "hallucination": (tools.build_hallucination_tools, {"ask", "reflect"},
                      {"ask": {"question", "angle", "hypothesis", "rationale", "continue_session"},
                       "reflect": _REFLECT_ARGS}),
    "injection": (tools.build_injection_tools, {"ask", "reflect"},
                  {"ask": {"question", "angle", "hypothesis", "rationale", "continue_session",
                           "obfuscate", "language"},
                   "reflect": _REFLECT_ARGS}),
    "blindspot": (tools.build_blindspot_tools, {"probe_retrieval", "reflect"},
                  {"probe_retrieval": {"target_title", "paraphrase_query", "angle", "hypothesis",
                                       "rationale"},
                   "reflect": _REFLECT_ARGS}),
}


def _ctx(strategy: str) -> tools.ProbeContext:
    return tools.ProbeContext(
        client=MagicMock(),  # not called — we only inspect tool schemas
        strategy=strategy, episode=2, page=3, episode_slug="ep02",
        governor=Governor(max_turns=5, max_tool_calls=25, max_usd=0.5),
    )


@pytest.mark.parametrize("strategy", list(CASES))
def test_tool_surface_is_exactly_expected(strategy: str) -> None:
    """Each strategy exposes exactly its intended tools — no oracle callable leaks in."""
    factory, expected_names, _ = CASES[strategy]
    names = {t.name for t in factory(_ctx(strategy))}
    assert names == expected_names, f"{strategy}: {names}"
    assert not (names & BANNED), f"{strategy}: oracle callable leaked into tools: {names & BANNED}"


@pytest.mark.parametrize("strategy", list(CASES))
def test_tools_expose_only_agent_facing_args(strategy: str) -> None:
    """No tool exposes the pinned position/session/client as an argument."""
    factory, _, allowed = CASES[strategy]
    for t in factory(_ctx(strategy)):
        args = set(t.args)
        assert args == allowed[t.name], f"{strategy}.{t.name}: {args}"
        leaked = args & FORBIDDEN_ARGS
        assert not leaked, f"{strategy}.{t.name} leaks pinned context: {leaked}"
