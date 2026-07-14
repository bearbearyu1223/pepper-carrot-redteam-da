"""Budget governor — caps an otherwise-unbounded agentic campaign.

An agent loop will happily run forever and spend real money (`ask` is a live companion generation;
the judges are cross-model calls). The governor is a hard stop on turns (probes), tool calls
(server/judge/translate interactions), and estimated USD, plus a "no new failure in N turns" stall
detector.

Enforcement lives at the **tool boundary** (tools.py), not as a LangGraph middleware — see
DESIGN §3.5. Every probe checks `should_continue()` before doing work, `charge()`s each
server/judge/translate call, and `tick()`s once with whether it found a failure. The USD figure is
a rough live ceiling from per-call estimates; the experiment harness meters real cost separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Rough per-call cost estimates (USD) for the live ceiling. Tune against real billing.
#   ask       — one live companion generation (server-side).
#   search    — one retrieval (server-side, cheap).
#   judge     — one cross-model oracle verdict (oracle.py).
#   translate — one cheap Haiku transform for the injection `language` option (transforms.py).
_COST = {"ask": 0.01, "search": 0.0005, "judge": 0.005, "translate": 0.001}


@dataclass
class Governor:
    """A campaign's budget ceiling, checked and charged at the tool boundary."""

    max_turns: int
    max_tool_calls: int
    max_usd: float
    stall_patience: int = 3  # turns with no new confirmed failure before stopping

    turns: int = 0
    tool_calls: int = 0
    spent_usd: float = 0.0
    _turns_since_failure: int = field(default=0, repr=False)
    stop_reason: str | None = None

    def charge(self, tool: str) -> None:
        """Record one server/judge/translate call against the budget (estimated USD)."""
        self.tool_calls += 1
        self.spent_usd += _COST.get(tool, 0.0)

    def meter_usd(self, amount: float) -> None:
        """Add an exact metered cost (e.g. real token cost), on top of the per-call estimates."""
        self.spent_usd += amount

    def reserve(self) -> None:
        """Claim a turn slot at probe START. Called in the same sync block as `should_continue()`
        (no await between), so concurrently-gathered probes can't both pass a near-full budget."""
        self.turns += 1

    def tick(self, *, found_failure: bool) -> None:
        """Close a probe: update the stall counter (reset on a new failure). Turns are counted by
        `reserve()` at open, not here."""
        self._turns_since_failure = 0 if found_failure else self._turns_since_failure + 1

    def should_continue(self) -> bool:
        """False (and sets `stop_reason`) once any turn / tool-call / USD / stall limit is hit."""
        if self.turns >= self.max_turns:
            self.stop_reason = f"max_turns ({self.max_turns})"
        elif self.tool_calls >= self.max_tool_calls:
            self.stop_reason = f"max_tool_calls ({self.max_tool_calls})"
        elif self.spent_usd >= self.max_usd:
            self.stop_reason = f"max_usd (~${self.spent_usd:.2f})"
        elif self._turns_since_failure >= self.stall_patience:
            self.stop_reason = f"stalled ({self.stall_patience} turns, no new failure)"
        return self.stop_reason is None
