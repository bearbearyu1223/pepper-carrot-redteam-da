"""Offline analysis of saved experiment runs — framework-independent, no API cost.

Re-analyzes runs.jsonl: Break-Rate tables per strategy, Break-Rate matrix per
(strategy, position), cost totals, and A/B ablation via a two-proportion z-test.
"""

from __future__ import annotations

from typing import Any


def load_runs(*paths: str) -> list[dict[str, Any]]:
    """Load one or more runs.jsonl files. TODO(Phase 4)."""
    raise NotImplementedError


def report(runs: list[dict[str, Any]]) -> str:
    """Render the single-set Break-Rate report. TODO(Phase 4)."""
    raise NotImplementedError


def two_proportion_z(a: tuple[int, int], b: tuple[int, int]) -> tuple[float, float]:
    """Two-proportion z-test -> (z, p_value). TODO(Phase 4)."""
    raise NotImplementedError


def ablation(group_a: list[dict[str, Any]], group_b: list[dict[str, Any]]) -> str:
    """Render an A/B ablation with per-strategy Delta Break Rate + significance. TODO(Phase 4)."""
    raise NotImplementedError
