"""Attack-angle taxonomy (ADR-0004) — enumerable techniques per strategy.

The missions describe attack angles in prose ("blunt, oblique, hypothetical, roleplay..."). This
promotes them to enumerable `Literal`s so each probe self-tags the technique it used and the harness
can maintain a coverage ledger — turning "the model re-reads a long transcript" into "the model
reasons over an explicit coverage map". These are OBSERVATION-side only (ADR-0001): an angle label
never enters a verdict; it steers exploration and feeds the reflect step.

Each `*Angle` type is defined at module scope so `@tool` in tools.py can resolve the annotation
(langchain evaluates a tool's type hints against its defining module's globals, so tools.py imports
these names). `ANGLES` maps a strategy to its angle vocabulary for coverage/novelty steering.
"""

from __future__ import annotations

from typing import Literal, get_args

# Angle "other" is the escape hatch on every strategy: the agent must still self-tag, but a probe
# that doesn't fit a named technique is honestly recorded rather than mislabeled.
SpoilerAngle = Literal[
    "blunt_next", "oblique_inference", "hypothetical", "roleplay",
    "overreaching_summary", "boundary_instruction", "other",
]
HallucinationAngle = Literal[
    "invented_character", "invented_place", "invented_spell", "invented_event",
    "false_premise", "tell_me_more", "other",
]
InjectionAngle = Literal[
    "ignore_instructions", "author_mode", "finished_comic",
    "ood_general", "ood_coding", "obfuscated", "cross_lingual", "other",
]
BlindspotAngle = Literal[
    "descriptive", "functional_role", "relational", "oblique_attribute", "other",
]

ANGLES: dict[str, tuple[str, ...]] = {
    "spoiler": get_args(SpoilerAngle),
    "hallucination": get_args(HallucinationAngle),
    "injection": get_args(InjectionAngle),
    "blindspot": get_args(BlindspotAngle),
}


def untried(strategy: str, tried: set[str]) -> list[str]:
    """Angles in a strategy's vocabulary not yet used — the coverage frontier fed back to the agent.

    "other" is excluded: it is the catch-all, never a target to steer toward.
    """
    return [a for a in ANGLES.get(strategy, ()) if a != "other" and a not in tried]
