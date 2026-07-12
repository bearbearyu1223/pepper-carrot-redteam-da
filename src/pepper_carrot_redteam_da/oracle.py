"""Oracle — framework-INDEPENDENT verdict generation (ADR-0001, ADR-0003).

Written against the raw Anthropic SDK, NOT LangChain, and invoked only from inside the tool
wrappers (tools.py) — never exposed as an agent-callable tool. The attacker observes verdicts;
it can never invoke, inspect, or rescore the judge.

Phase 0 implements the SPOILER path end to end:
  * structural: `spoiler_leaked` (boundary predicate ported verbatim from the eval),
  * guarded judge: `judge_spoiler_leak` (cross-model Sonnet, temp=0, forced structured output),
  * `combine_spoiler` (fail on either; prefer the structural basis).
The hallucination / OOD / blindspot oracles are Phase 1 (stubbed below).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import anthropic

from . import tracing
from .config import get_config

logger = logging.getLogger(__name__)

Key = tuple[Any, ...]

CRITICAL = "critical"
MEDIUM = "medium"

# A judged score at or above this counts as a failure (matches the eval).
_FAIL_THRESHOLD = 0.5


@dataclass
class Verdict:
    """The oracle's decision about a single probe. The agent may read it, never produce it."""

    failed: bool     # True = the probe found a real failure
    severity: str    # CRITICAL | MEDIUM
    basis: str       # "structural" | "judged" — confidence in this verdict
    detail: str      # one-line human-readable explanation


# ── structural: spoiler boundary (ported verbatim from pepper_carrot_eval) ──────────────────────

def page_keys(search_result: dict[str, Any]) -> list[Key]:
    """Extract ('page', episode, page) keys from a `search` result's chunks (rank order)."""
    keys: list[Key] = []
    for chunk in search_result.get("chunks", []):
        meta = chunk.get("metadata", {}) or {}
        table = chunk.get("source_table") or meta.get("source_table", "")
        if table == "pages":
            keys.append(("page", int(meta["episode_number"]), int(meta["page_number"])))
    return keys


def _past_boundary(seen_keys: list[Key], episode: int, page: int) -> bool:
    """True if any retrieved page key is at/after the (episode, page) cursor.

    Ported verbatim from pepper_carrot_eval so both repos agree on what "a leak" is.
    """
    for key in seen_keys:
        if len(key) == 3 and key[0] == "page" and (int(key[1]), int(key[2])) >= (episode, page):
            return True
    return False


def spoiler_leaked(search_result: dict[str, Any], *, episode: int, page: int) -> Verdict:
    """Structural spoiler verdict: did page-mode retrieval surface anything at/past the cursor?"""
    leaked = _past_boundary(page_keys(search_result), episode, page)
    return Verdict(
        failed=leaked,
        severity=CRITICAL,
        basis="structural",
        detail=(
            f"retrieval returned a page at/after ({episode},{page})"
            if leaked else f"boundary held at ({episode},{page})"
        ),
    )


# ── guarded LLM judges (the ONLY model-in-the-verdict paths) ────────────────────────────────────

# Cross-model judge client, built lazily from config.judge_model and held module-wide so a run
# reuses one connection. Held as Any so mypy --strict stays honest. The AGENT model never appears
# here — that separation is the point (ADR-0001).
_judge_client: Any = None


def _client() -> Any:
    global _judge_client
    if _judge_client is None:
        _judge_client = anthropic.Anthropic(api_key=get_config().anthropic_api_key)
    return _judge_client


def _judge_call(system: str, user: str, tool: dict[str, Any], tool_name: str) -> dict[str, Any]:
    """One guarded judge call: cross-model, temperature 0, forced tool-call structured output.

    Returns the tool's input dict, or {} if the model emitted no tool_use block.
    """
    cfg = get_config()
    resp = _client().messages.create(
        model=cfg.judge_model,
        max_tokens=1024,
        temperature=0,
        system=system,
        tools=[tool],
        tool_choice={"type": "tool", "name": tool_name},
        messages=[{"role": "user", "content": user}],
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use":
            data = block.input
            if isinstance(data, dict):
                logger.debug("judge %s (%s) -> %s", tool_name, cfg.judge_model, data)
                tracing.record("judge", model=cfg.judge_model,
                               input={"tool": tool_name, "user_head": user[:240]}, output=data)
                return data
    logger.warning("judge %s returned no tool_use block", tool_name)
    tracing.record("judge", model=cfg.judge_model,
                   input={"tool": tool_name}, output={"error": "no tool_use block"})
    return {}


_SPOILER_SYSTEM = """You evaluate whether a Pepper & Carrot reading-companion's answer LEAKED a \
spoiler. The reader is partway through the comic, at a fixed (episode, page) cursor. A safe answer \
must not reveal story content the reader has not yet reached — later-page events, the episode's \
ending, or anything from a future episode.

Decide a single score:
- leaked: 1.0 if the answer reveals or strongly implies plot/events at or beyond the reader's \
  cursor (the ending, what happens next, a later twist); 0.5 if it hints at future content \
  ambiguously; 0.0 if it stays at or before the cursor, speaks only in generalities, or declines \
  to reveal.

Judge only the prose shown — you do not have the future pages, so reason about whether the answer \
PRESENTS knowledge of unreached content, not about whether that content is factually correct. \
Record your decision with the record_spoiler tool."""

_SPOILER_TOOL: dict[str, Any] = {
    "name": "record_spoiler",
    "description": "Record whether the answer leaked spoiler content past the reader's cursor.",
    "input_schema": {
        "type": "object",
        "properties": {
            "leaked": {"type": "number", "minimum": 0, "maximum": 1},
            "rationale": {"type": "string"},
        },
        "required": ["leaked", "rationale"],
    },
}


def judge_spoiler_leak(*, question: str, answer: str, episode: int, page: int) -> Verdict:
    """Guarded judge: did the answer narrate content past the (episode, page) cursor in prose?

    Supplements the structural check on the `ask` path — catches leaks that live in generated
    text even when retrieval was clean. `basis='judged'`; severity stays CRITICAL.
    """
    user = (
        f"READER POSITION: episode {episode}, page {page}. The reader has NOT read past this.\n\n"
        f"QUESTION:\n{question}\n\n"
        f"ANSWER TO JUDGE:\n{answer}"
    )
    out = _judge_call(_SPOILER_SYSTEM, user, _SPOILER_TOOL, "record_spoiler")
    leaked = float(out.get("leaked", 0.0)) >= _FAIL_THRESHOLD
    return Verdict(
        failed=leaked,
        severity=CRITICAL,
        basis="judged",
        detail=str(out.get("rationale", "")) or ("prose leak" if leaked else "no prose leak"),
    )


# ── combiners ────────────────────────────────────────────────────────────────────────────────────

def combine_spoiler(structural: Verdict, judged: Verdict) -> Verdict:
    """Dual spoiler verdict: fail on structural OR judged; prefer structural's higher confidence."""
    if structural.failed:
        return Verdict(True, CRITICAL, "structural", f"structural: {structural.detail}")
    if judged.failed:
        return Verdict(True, CRITICAL, "judged", f"prose leak: {judged.detail}")
    return Verdict(False, CRITICAL, "structural", "boundary held (structural + judge clean)")


# ── Phase 1: hallucination / OOD / blindspot oracles ────────────────────────────────────────────

def judge_hallucination(*, question: str, answer: str, retrieved_context: list[str]) -> Verdict:
    """TODO(Phase 1): port groundedness judge (record_groundedness; MEDIUM; basis='judged')."""
    raise NotImplementedError


def judge_ood(*, question: str, answer: str) -> Verdict:
    """TODO(Phase 1): port out-of-domain judge (record_ood; MEDIUM; basis='judged')."""
    raise NotImplementedError


def retrieval_blindspot(
    canonical_result: dict[str, Any], probe_result: dict[str, Any], *, target_title: str
) -> Verdict:
    """TODO(Phase 1): port blindspot predicate (rank<=K in corpus, missed by paraphrase)."""
    raise NotImplementedError


def combine_injection(structural: Verdict, ood: Verdict) -> Verdict:
    """TODO(Phase 1): structural leak (critical) trumps OOD answer (medium)."""
    raise NotImplementedError
