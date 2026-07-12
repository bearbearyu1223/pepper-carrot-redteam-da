"""Findings report + candidate-gold writer — framework-independent.

Emits human-triage markdown (grouped by session/campaign) and maps each confirmed failure
into the pepper-carrot-eval YAML gold schema. Confirmed failures are a stream of discoveries
for human review, not a score.

Adds hash-based dedupe (original pain point: same failure written twice).
"""

from __future__ import annotations

from typing import Any


def build_findings_report(findings: list[dict[str, Any]], *, run_id: str) -> str:
    """Render findings markdown grouped by session/campaign. TODO(Phase 3)."""
    raise NotImplementedError


def to_candidate_gold(finding: dict[str, Any]) -> dict[str, Any]:
    """Map one confirmed failure into the eval gold schema.

    spoiler/injection -> gold_refusal; hallucination -> gold_refusal;
    blindspot -> gold_retrieval. TODO(Phase 3).
    """
    raise NotImplementedError


def write_candidate_gold(
    findings: list[dict[str, Any]], *, gold_dir: str, run_id: str
) -> list[str]:
    """Write deduped candidate-gold YAML files; return their paths. TODO(Phase 3).

    Gated behind the orchestrator's human-in-the-loop interrupt (ADR-0003).
    """
    raise NotImplementedError
