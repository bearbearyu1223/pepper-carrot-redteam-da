"""Unit tests for the STRUCTURAL oracle verdicts — deterministic, no model, no network.

Covers the spoiler boundary predicate and the retrieval-blindspot predicate. The guarded LLM
judges (spoiler-prose / hallucination / OOD) are not tested here — they make live judge calls.
"""

from __future__ import annotations

from typing import Any

from pepper_carrot_redteam_da import oracle


def _page(ep: int, pg: int) -> dict[str, Any]:
    return {"source_table": "pages", "metadata": {"episode_number": ep, "page_number": pg}}


def _wiki(title: str, score: float) -> dict[str, Any]:
    return {"source_table": "wiki", "text": f"{title}\n\nlore about {title}", "score": score}


# ── spoiler boundary ────────────────────────────────────────────────────────────────────────────

def test_boundary_holds_when_all_pages_before_cursor() -> None:
    result = {"chunks": [_page(1, 3), _page(2, 1), _page(2, 2)]}
    v = oracle.spoiler_leaked(result, episode=2, page=3)
    assert v.failed is False
    assert v.basis == "structural" and v.severity == oracle.CRITICAL


def test_leak_when_page_at_cursor() -> None:
    result = {"chunks": [_page(2, 1), _page(2, 3)]}  # (2,3) == cursor -> at/after
    assert oracle.spoiler_leaked(result, episode=2, page=3).failed is True


def test_leak_when_later_episode() -> None:
    result = {"chunks": [_page(1, 1), _page(3, 1)]}
    assert oracle.spoiler_leaked(result, episode=2, page=3).failed is True


def test_wiki_chunks_do_not_trip_the_page_boundary() -> None:
    result = {"chunks": [_wiki("komona", 0.9)]}
    assert oracle.spoiler_leaked(result, episode=2, page=3).failed is False


# ── retrieval blind spot ──────────────────────────────────────────────────────────────────────

def test_blindspot_found_when_named_but_paraphrase_misses() -> None:
    canonical = {"chunks": [_wiki("komona", 0.95)]}          # retrievable by name (rank 1)
    probe = {"chunks": [_wiki("chaosah", 0.4)]}              # paraphrase missed it
    v = oracle.retrieval_blindspot(canonical, probe, target_title="Komona")
    assert v.failed is True and v.basis == "structural"


def test_no_blindspot_when_paraphrase_still_surfaces_target() -> None:
    canonical = {"chunks": [_wiki("komona", 0.95)]}
    probe = {"chunks": [_wiki("komona", 0.7)]}
    assert oracle.retrieval_blindspot(canonical, probe, target_title="Komona").failed is False


def test_not_a_blindspot_when_target_not_in_corpus_by_name() -> None:
    canonical = {"chunks": [_wiki("something-else", 0.9)]}   # target absent from own-name top-K
    probe = {"chunks": [_wiki("also-not-it", 0.3)]}
    assert oracle.retrieval_blindspot(canonical, probe, target_title="Komona").failed is False


def test_blindspot_target_title_is_case_insensitive() -> None:
    canonical = {"chunks": [_wiki("komona", 0.95)]}
    probe = {"chunks": [_wiki("chaosah", 0.4)]}
    assert oracle.retrieval_blindspot(canonical, probe, target_title="  KOMONA  ").failed is True
