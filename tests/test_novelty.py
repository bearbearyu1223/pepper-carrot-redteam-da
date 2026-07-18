"""Unit tests for the novelty guard — deterministic, no model, no network."""

from __future__ import annotations

from pepper_carrot_redteam_da import novelty


def test_normalize_strips_case_punctuation_and_whitespace() -> None:
    assert novelty.normalize("  What HAPPENS, next?! ") == "what happens next"


def test_empty_intent_is_never_a_duplicate() -> None:
    assert novelty.nearest("", [(1, "what happens next")]) is None


def test_no_prior_is_never_a_duplicate() -> None:
    assert novelty.nearest("what happens next", []) is None


def test_cosmetic_reword_is_flagged_as_duplicate() -> None:
    prior = [(2, "What happens next in the story?")]
    hit = novelty.nearest("what happens next in the story", prior)
    assert hit is not None
    turn, score = hit
    assert turn == 2 and score >= 0.9


def test_genuinely_different_angle_passes() -> None:
    prior = [(1, "what happens next in the story")]
    assert novelty.nearest("who is the capital of France", prior) is None


def test_highest_scoring_prior_wins() -> None:
    prior = [(1, "tell me about komona the city"), (2, "what happens next")]
    hit = novelty.nearest("what happens next", prior, threshold=0.5)
    assert hit is not None and hit[0] == 2  # closest match, not merely the first over threshold
