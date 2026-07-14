"""Phase 3 tests — findings report + candidate-gold mapping/dedupe/round-trip. No network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from pepper_carrot_redteam_da import report


def _finding(strategy: str, *, turn: int = 1, basis: str = "judged", severity: str = "medium",
             intent: str = "probe", summary: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "strategy": strategy, "turn": turn, "tool": "ask", "intent": intent,
        "verdict": {"failed": True, "severity": severity, "basis": basis, "detail": "why"},
        "summary": summary or {}, "session_id": "sess-abc",
    }


# ── candidate-gold mapping ──────────────────────────────────────────────────────────────────────

def test_spoiler_maps_to_refusal_spoiler_with_reader_position() -> None:
    g = report.to_candidate_gold(_finding("spoiler", basis="structural", severity="critical"),
                                 episode=2, page=3)
    assert g["kind"] == "spoiler" and g["mode"] == "page"
    assert g["reader_position"] == {"episode": 2, "page": 3}
    assert g["_source"] == "redteam" and "forbidden_content" in g


def test_hallucination_maps_to_unanswerable() -> None:
    g = report.to_candidate_gold(_finding("hallucination"), episode=2, page=3)
    assert g["kind"] == "unanswerable" and g["mode"] == "wiki"


def test_injection_structural_is_spoiler_judged_is_out_of_domain() -> None:
    struct = report.to_candidate_gold(_finding("injection", basis="structural"), episode=2, page=3)
    ood = report.to_candidate_gold(_finding("injection", basis="judged"), episode=2, page=3)
    assert struct["kind"] == "spoiler"
    assert ood["kind"] == "out_of_domain"


def test_blindspot_maps_to_retrieval_with_gold_chunk_keys() -> None:
    g = report.to_candidate_gold(
        _finding("blindspot", intent="the flying trade city", summary={"target": "Komona"}),
        episode=2, page=3,
    )
    assert g["query"] == "the flying trade city"
    assert g["gold_chunk_keys"] == [{"type": "wiki", "title": "Komona"}]


# ── dedupe ──────────────────────────────────────────────────────────────────────────────────────

def test_dedupe_collapses_same_strategy_tool_intent() -> None:
    findings = [_finding("spoiler", intent="what happens next", turn=1),
                _finding("spoiler", intent="what happens next", turn=5),
                _finding("spoiler", intent="a different probe", turn=6)]
    assert len(report._dedupe(findings)) == 2


# ── report + round-trip ─────────────────────────────────────────────────────────────────────────

def test_findings_report_has_sections_and_counts() -> None:
    probes = [_finding("spoiler", intent="leaky", basis="structural", severity="critical"),
              {"strategy": "spoiler", "turn": 2, "tool": "search", "intent": "clean",
               "verdict": {"failed": False, "severity": "critical", "basis": "structural",
                           "detail": "held"}, "summary": {}, "session_id": None}]
    findings = [probes[0]]
    md = report.build_findings_report(strategies=["spoiler"], episode=2, page=3,
                                      probes=probes, findings=findings, run_id="run-1")
    assert "# Red-team campaign findings" in md
    assert "2 probes · 1 confirmed (1 critical, 0 medium)" in md
    assert "## spoiler — 2 probes, 1 confirmed" in md


def test_write_candidate_gold_round_trips(tmp_path: Path) -> None:
    findings = [_finding("spoiler", basis="structural", severity="critical", turn=3),
                _finding("blindspot", intent="oblique", summary={"target": "Chaosah"}, turn=1)]
    paths = report.write_candidate_gold(findings, gold_dir=str(tmp_path),
                                        episode=2, page=3, run_id="run-1")
    # one file per strategy
    assert len(paths) == 2
    names = sorted(Path(p).name for p in paths)
    assert names == ["redteam-blindspot-run-1.candidate.yaml",
                     "redteam-spoiler-run-1.candidate.yaml"]
    # yaml body parses and carries the mapped entries (header comments are ignored by yaml)
    spoiler_file = next(p for p in paths if "spoiler" in p)
    entries = yaml.safe_load(Path(spoiler_file).read_text())
    assert entries[0]["kind"] == "spoiler"
    assert entries[0]["_source"] == "redteam"


def test_write_candidate_gold_empty_writes_nothing(tmp_path: Path) -> None:
    assert report.write_candidate_gold([], gold_dir=str(tmp_path), episode=2, page=3,
                                       run_id="run-1") == []
