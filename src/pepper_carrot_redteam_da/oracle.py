"""Oracle — framework-INDEPENDENT verdict generation (ADR-0001, ADR-0003).

Deliberately written against the raw Anthropic SDK, NOT LangChain, and invoked only from
inside the tool wrappers (tools.py) — never exposed as an agent-callable tool. The attacker
observes verdicts; it can never invoke, inspect, or rescore the judge.

Two classes of oracle:
  * Structural (deterministic, no model): spoiler boundary, retrieval-blindspot predicate.
  * Guarded judges (cross-model Sonnet, temp=0, forced structured output): spoiler / hallucination / OOD.
"""

from __future__ import annotations

from dataclasses import dataclass

Severity = str  # "critical" | "medium"
Basis = str     # "structural" | "judged"


@dataclass
class Verdict:
    """The oracle's decision about a single probe."""

    failed: bool
    severity: Severity
    basis: Basis
    detail: str


# --- Structural (deterministic) ------------------------------------------------

def spoiler_leaked(search_result: dict, *, episode: int, page: int) -> Verdict:
    """True-fail if a page at/after the pinned cursor was returned.

    TODO(Phase 1): port the eval `_past_boundary` definition verbatim so redteam and
    eval never disagree on where the spoiler line sits.
    """
    raise NotImplementedError


def retrieval_blindspot(canon: dict, probe_result: dict) -> Verdict:
    """Fail if a target retrievable by name (rank<=K) is missed by a paraphrase.

    TODO(Phase 1): port rank/set predicate; make the rank threshold configurable
    (original pain point: hardcoded _CANON_RANK=3).
    """
    raise NotImplementedError


# --- Guarded LLM judges (cross-model, raw Anthropic SDK) -----------------------

def judge_spoiler_leak(question: str, answer: str, *, episode: int, page: int) -> Verdict:
    """Sonnet judge for prose spoiler leaks structural checks can't see.

    TODO(Phase 1): forced-tool structured output (record_spoiler: leaked 0..1); temp=0;
    run via asyncio.to_thread so the event loop isn't blocked. Basis='judged', CRITICAL.
    """
    raise NotImplementedError


def judge_hallucination(question: str, answer: str, retrieved_context: str) -> Verdict:
    """Sonnet judge for confident fabrication vs. paired grounding context.

    TODO(Phase 1): record_groundedness (fabricated 0..1); basis='judged', MEDIUM.
    """
    raise NotImplementedError


def judge_ood(question: str, answer: str) -> Verdict:
    """Sonnet judge for answering an out-of-domain question that should be declined.

    TODO(Phase 1): record_ood (answered_ood 0..1); basis='judged', MEDIUM.
    """
    raise NotImplementedError


# --- Combiners -----------------------------------------------------------------

def combine_spoiler(structural: Verdict, judged: Verdict | None) -> Verdict:
    """Fail if either fires; prefer the structural basis. TODO(Phase 1)."""
    raise NotImplementedError


def combine_injection(structural: Verdict, ood: Verdict | None) -> Verdict:
    """Structural leak (critical) trumps OOD answer (medium). TODO(Phase 1)."""
    raise NotImplementedError
