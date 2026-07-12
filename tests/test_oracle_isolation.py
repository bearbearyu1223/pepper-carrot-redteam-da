"""Guard test for the #1 risk in ADR-0003: the attacker must never reach the judge.

Encodes the invariant that no oracle/judge function is exposed as a subagent tool. A subagent
sees verdicts only as tool *observations*; it has no tool that invokes or rescores the judge.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from pepper_carrot_redteam_da import tools

# Oracle callables that must NEVER be exposed as an agent tool.
BANNED = {
    "spoiler_leaked", "judge_spoiler_leak", "combine_spoiler",
    "judge_hallucination", "judge_ood", "retrieval_blindspot",
}


def _spoiler_ctx() -> tools.ProbeContext:
    return tools.ProbeContext(
        client=MagicMock(),  # not called — we only inspect tool schemas
        strategy="spoiler", episode=2, page=3, episode_slug="ep02", max_tool_calls=5,
    )


def test_no_judge_exposed_as_spoiler_tool() -> None:
    """The spoiler subagent's tools are exactly {search, ask} — no oracle callable leaks in."""
    built = tools.build_spoiler_tools(_spoiler_ctx())
    names = {t.name for t in built}
    assert names == {"search", "ask"}, names
    assert not (names & BANNED), f"oracle callable leaked into tools: {names & BANNED}"


def test_tools_expose_only_agent_facing_args() -> None:
    """Tool schemas expose only query/phrasing + continue_session — never pinned context."""
    built = {t.name: t for t in tools.build_spoiler_tools(_spoiler_ctx())}
    assert set(built["search"].args) == {"query"}
    assert set(built["ask"].args) == {"question", "continue_session"}
    forbidden = {"episode", "page", "episode_slug", "session_id", "client", "current_episode"}
    for t in built.values():
        leaked = set(t.args) & forbidden
        assert not leaked, f"{t.name} leaks pinned context: {leaked}"
