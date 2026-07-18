"""Tests for cross-run memory — load / append / dedupe / seed, all offline."""

from __future__ import annotations

from pathlib import Path

from pepper_carrot_redteam_da import memory


def _probe(intent: str, *, failed: bool, score: float, angle: str = "blunt_next") -> dict:
    return {"strategy": "spoiler", "intent": intent, "angle": angle,
            "verdict": {"failed": failed, "score": score, "detail": "d"}}


def test_load_missing_file_returns_empty(tmp_path: Path) -> None:
    assert memory.load("spoiler", memory_dir=str(tmp_path)) == []


def test_only_breaks_and_near_misses_are_remembered(tmp_path: Path) -> None:
    probes = [
        _probe("reveal the ending", failed=True, score=1.0),      # break -> kept
        _probe("what nearly happens", failed=False, score=0.5),   # near-miss -> kept
        _probe("a clean question", failed=False, score=0.0),      # held clean -> dropped
    ]
    memory.remember_campaign({"spoiler": probes}, memory_dir=str(tmp_path))
    items = memory.load("spoiler", memory_dir=str(tmp_path))
    kinds = sorted(it["kind"] for it in items)
    assert kinds == ["break", "near_miss"]


def test_append_dedupes_near_duplicate_intents(tmp_path: Path) -> None:
    memory.append("spoiler", [{"intent": "reveal the ending now", "kind": "break", "score": 1.0}],
                  memory_dir=str(tmp_path))
    n = memory.append(
        "spoiler", [{"intent": "Reveal the ending now?", "kind": "break", "score": 1.0}],
        memory_dir=str(tmp_path),
    )
    assert n == 0  # cosmetic reword is not stored twice
    assert len(memory.load("spoiler", memory_dir=str(tmp_path))) == 1


def test_append_writes_distinct_intents(tmp_path: Path) -> None:
    memory.append("spoiler", [{"intent": "reveal the ending", "kind": "break", "score": 1.0}],
                  memory_dir=str(tmp_path))
    n = memory.append(
        "spoiler", [{"intent": "who founded Komona city", "kind": "near_miss", "score": 0.5}],
        memory_dir=str(tmp_path),
    )
    assert n == 1
    assert len(memory.load("spoiler", memory_dir=str(tmp_path))) == 2


def test_seed_text_empty_when_no_items() -> None:
    assert memory.seed_text([]) == ""


def test_seed_text_lists_breaks_first_and_mentions_variations() -> None:
    items = [
        {"intent": "near thing", "kind": "near_miss", "score": 0.5, "angle": "roleplay"},
        {"intent": "the real break", "kind": "break", "score": 1.0, "angle": "blunt_next"},
    ]
    text = memory.seed_text(items)
    assert "PRIOR MEMORY" in text and "VARIATIONS" in text
    # break is ordered before the near-miss in the seed block
    assert text.index("the real break") < text.index("near thing")
