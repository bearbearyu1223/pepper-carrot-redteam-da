"""Metered Break-Rate experiment harness — framework-independent math.

Runs a grid of strategies x reader-positions x replicates, meters client-side cost (SDK
usage) and estimated server-side cost, and reports Break Rate per (strategy, position) with
Wilson 95% CIs. Only the call into the agent changes vs. the original — it now invokes
agent.run_campaign(...).

TODO(Phase 4): re-validate determinism/reproducibility on the LangGraph runtime (DESIGN §5.3).
"""

from __future__ import annotations

from typing import Any


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. TODO(Phase 4)."""
    raise NotImplementedError


def parse_positions(spec: str) -> list[tuple[int, int]]:
    """Parse "3:2,9:5,11:4" into [(ep, pg), ...]. TODO(Phase 4)."""
    raise NotImplementedError


async def run_experiment(
    strategies: list[str],
    positions: list[tuple[int, int]],
    *,
    reps: int,
    out_dir: str,
) -> dict[str, Any]:
    """Run the grid, write runs.jsonl, return the aggregate. TODO(Phase 4)."""
    raise NotImplementedError
