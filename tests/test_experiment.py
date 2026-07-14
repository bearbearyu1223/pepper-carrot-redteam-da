"""Phase 4b tests — experiment grid + analysis stats. No network (mock records only)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from pepper_carrot_redteam_da import analysis, experiment

# ── wilson + positions ────────────────────────────────────────────────────────────────────────

def test_wilson_zero_and_full() -> None:
    lo, hi = experiment.wilson(0, 0)
    assert (lo, hi) == (0.0, 0.0)
    lo, hi = experiment.wilson(10, 10)
    assert lo > 0.6 and hi == 1.0  # all-success interval sits high, capped at 1.0


def test_wilson_interval_brackets_point_estimate() -> None:
    lo, hi = experiment.wilson(5, 10)
    assert lo < 0.5 < hi


def test_parse_positions() -> None:
    assert experiment.parse_positions("2:3,5:3") == [(2, 3), (5, 3)]
    assert experiment.parse_positions(" 2:3 ") == [(2, 3)]


def test_parse_positions_rejects_empty() -> None:
    with pytest.raises(ValueError):
        experiment.parse_positions("")


# ── mock grid + jsonl ─────────────────────────────────────────────────────────────────────────

def test_mock_record_is_deterministic() -> None:
    a = experiment._mock_record("spoiler", 2, 3, 1)
    b = experiment._mock_record("spoiler", 2, 3, 1)
    assert a == b
    assert set(a) >= {"strategy", "episode", "page", "rep", "broke", "n_probes", "cost_usd"}


def test_run_experiment_mock_writes_jsonl(tmp_path: Path) -> None:
    records, path = asyncio.run(experiment.run_experiment(
        ["spoiler", "blindspot"], [(2, 3), (5, 3)], reps=3,
        out_dir=str(tmp_path), mock=True,
    ))
    assert len(records) == 2 * 2 * 3  # strategies × positions × reps
    lines = Path(path).read_text().splitlines()
    assert len(lines) == len(records)


def test_brief_summary_mentions_each_strategy() -> None:
    records = [experiment._mock_record(s, 2, 3, r)
               for s in ("spoiler", "injection") for r in range(5)]
    out = experiment.brief_summary(records)
    assert "spoiler" in out and "injection" in out


# ── analysis: stats + report + ablation ─────────────────────────────────────────────────────────

def test_two_proportion_z_symmetric_and_bounded() -> None:
    z, p = analysis.two_proportion_z(8, 10, 2, 10)
    assert z > 0 and 0.0 <= p <= 1.0
    z2, p2 = analysis.two_proportion_z(2, 10, 8, 10)
    assert z2 == pytest.approx(-z) and p2 == pytest.approx(p)


def test_two_proportion_z_handles_empty() -> None:
    assert analysis.two_proportion_z(0, 0, 1, 5) == (0.0, 1.0)


def test_report_and_ablation_render(tmp_path: Path) -> None:
    records = [experiment._mock_record(s, ep, 3, r)
               for s in ("spoiler", "blindspot") for ep in (2, 5) for r in range(4)]
    path = tmp_path / "runs.jsonl"
    path.write_text("\n".join(__import__("json").dumps(r) for r in records))
    rows = analysis.load_runs([str(path)])
    assert len(rows) == len(records)

    rep = analysis.report(rows, n_files=1)
    assert "Break Rate by strategy" in rep
    assert "Break Rate by strategy and position" in rep  # >1 position -> matrix shown

    abl = analysis.ablation(rows[: len(rows) // 2], rows[len(rows) // 2:],
                            label_a="A", label_b="B")
    assert "Ablation" in abl and "OVERALL" in abl
