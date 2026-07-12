"""Budget governor — re-homed as DeepAgents/LangGraph middleware (ADR-0003).

Preserves the original caps: max_turns, max_tool_calls, max_usd, stall_patience. As
middleware it observes each tool call, charges the estimated cost, ticks the stall
counter, and short-circuits the run when a cap is hit.

OPEN RISK (DESIGN §5.2): LangGraph token/overhead reporting differs from the raw SDK.
Re-validate MAX_USD accuracy against actual runtime usage before trusting budgets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Per-tool cost estimates (USD) — TODO(Phase 4): re-meter against the new runtime.
_COST = {"ask": 0.01, "search": 0.0005, "judge": 0.005, "translate": 0.001}


@dataclass
class Budget:
    max_turns: int
    max_tool_calls: int
    max_usd: float
    stall_patience: int

    turns: int = 0
    tool_calls: int = 0
    spent_usd: float = 0.0
    stall: int = 0
    findings: int = field(default=0)

    def charge(self, tool: str) -> None:
        """Charge estimated cost for a tool call. TODO(Phase 4)."""
        raise NotImplementedError

    def tick(self, found_failure: bool) -> None:
        """Advance a turn; reset or increment the stall counter. TODO(Phase 4)."""
        raise NotImplementedError

    def should_continue(self) -> bool:
        """False once any cap (turns/tool_calls/usd/stall) is hit. TODO(Phase 4)."""
        raise NotImplementedError


class GovernorMiddleware:
    """LangGraph middleware wrapping a Budget. TODO(Phase 4): implement hooks.

    Intended to hook the tool-call lifecycle so the run stops cleanly at a cap.
    """

    def __init__(self, budget: Budget) -> None:
        self._budget = budget
