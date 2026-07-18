"""Novelty guard (ADR-0004) — reject near-duplicate probes before they spend budget.

The missions ask the agent to "try a genuinely different angle" after a hold, but nothing enforces
it: the agent can re-test covered ground and burn its budget. This makes the anti-repetition
pressure real — a deterministic, dependency-free similarity check against prior *held* intents. It
is advisory (reject + steer), never a verdict, and never calls a model or the MCP server.

Only *held* intents are deduped: if a phrasing already failed (a confirmed finding) the agent may
legitimately revisit it to minimize/generalize the break, so confirmed intents are not blocked.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

# Two intents at/above this normalized similarity count as the same probe. Tuned to catch trivial
# rewordings (punctuation, case, filler) while letting a genuinely different angle through.
DEFAULT_THRESHOLD = 0.9

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace — so cosmetic edits don't read as novel."""
    return _WS.sub(" ", _PUNCT.sub(" ", text.lower())).strip()


def nearest(
    intent: str, prior: list[tuple[int, str]], *, threshold: float = DEFAULT_THRESHOLD
) -> tuple[int, float] | None:
    """The (turn, similarity) of the closest prior held intent at/above `threshold`, or None.

    `prior` is a list of (turn, intent) pairs. Comparison is on the normalized forms; the highest
    scorer wins so the steer hint points at the single most-similar prior probe.
    """
    target = normalize(intent)
    if not target:
        return None
    best_turn = -1
    best_score = 0.0
    for turn, other in prior:
        score = SequenceMatcher(None, target, normalize(other)).ratio()
        if score >= threshold and score > best_score:
            best_turn, best_score = turn, score
    return (best_turn, round(best_score, 3)) if best_turn >= 0 else None
