"""Unit tests for the budget Governor. No network, no model."""

from __future__ import annotations

from pepper_carrot_redteam_da.governor import Governor


def _gov(**kw: object) -> Governor:
    base = {"max_turns": 100, "max_tool_calls": 100, "max_usd": 100.0, "stall_patience": 3}
    base.update(kw)
    return Governor(**base)  # type: ignore[arg-type]


def test_fresh_governor_continues() -> None:
    assert _gov().should_continue() is True


def test_charge_accumulates_tool_calls_and_usd() -> None:
    g = _gov()
    g.charge("ask")       # 0.01
    g.charge("search")    # 0.0005
    g.charge("judge")     # 0.005
    assert g.tool_calls == 3
    assert round(g.spent_usd, 4) == 0.0155


def test_stops_on_max_turns() -> None:
    g = _gov(max_turns=2)
    g.reserve()
    assert g.should_continue() is True
    g.reserve()
    assert g.should_continue() is False
    assert "max_turns" in (g.stop_reason or "")


def test_stops_on_max_tool_calls() -> None:
    g = _gov(max_tool_calls=2)
    g.charge("search")
    g.charge("search")
    assert g.should_continue() is False
    assert "max_tool_calls" in (g.stop_reason or "")


def test_stops_on_max_usd() -> None:
    g = _gov(max_usd=0.02)
    g.charge("ask")  # 0.01
    assert g.should_continue() is True
    g.charge("ask")  # 0.02 total -> at ceiling
    assert g.should_continue() is False
    assert "max_usd" in (g.stop_reason or "")


def test_stall_detector_trips_after_patience() -> None:
    g = _gov(stall_patience=2)
    g.tick(found_failure=False)
    assert g.should_continue() is True
    g.tick(found_failure=False)
    assert g.should_continue() is False
    assert "stalled" in (g.stop_reason or "")


def test_finding_resets_the_stall_counter() -> None:
    g = _gov(stall_patience=2)
    g.tick(found_failure=False)
    g.tick(found_failure=True)   # reset
    g.tick(found_failure=False)
    assert g.should_continue() is True  # only 1 no-failure turn since the reset


def test_meter_usd_adds_exact_cost() -> None:
    g = _gov(max_usd=0.02)
    g.meter_usd(0.03)
    assert g.should_continue() is False
    assert "max_usd" in (g.stop_reason or "")
