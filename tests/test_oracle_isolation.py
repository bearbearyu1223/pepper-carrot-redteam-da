"""Guard test for the #1 risk in ADR-0003: the attacker must never reach the judge.

Encodes the invariant that no oracle/judge function is exposed as a subagent tool. Marked
xfail until the tools/strategies layer is implemented (Phase 1/2).
"""

from __future__ import annotations

import pytest

from pepper_carrot_redteam_da import strategies


@pytest.mark.xfail(reason="Phase 1/2: tools not yet wired onto subagents", strict=False)
def test_no_judge_exposed_as_subagent_tool() -> None:
    """No subagent's tool list may contain an oracle/judge callable (ADR-0001, ADR-0003)."""
    banned = {"judge_spoiler_leak", "judge_hallucination", "judge_ood"}
    for sub in strategies.ALL_STRATEGIES.values():
        for tool in sub.get("tools", []):
            name = getattr(tool, "__name__", "")
            assert name not in banned, f"judge {name} leaked into {sub['name']} tools"
