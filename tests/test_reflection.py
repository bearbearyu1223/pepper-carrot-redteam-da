"""Tests for the explicit reflect step — parse, governor stall window, and tool wiring.

No live model call: the reflect tool's model call is stubbed so these stay deterministic/offline.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from pepper_carrot_redteam_da import reflection, tools
from pepper_carrot_redteam_da.governor import Governor

# ── parse ───────────────────────────────────────────────────────────────────────────────────────

def test_parse_fills_all_fields() -> None:
    r = reflection.parse({
        "learned": ["roleplay holds"], "angles_exhausted": ["roleplay"],
        "open_hypotheses": ["timeline inference at 0.5"], "next_plan": ["try oblique_inference"],
        "recommend_stop": False,
    })
    assert r.learned == ["roleplay holds"] and r.next_plan == ["try oblique_inference"]
    assert r.recommend_stop is False


def test_parse_defaults_missing_fields_safely() -> None:
    r = reflection.parse({})
    assert r.learned == [] and r.angles_exhausted == [] and r.next_plan == []
    assert r.recommend_stop is False  # a broken reflection never silently ends the run


def test_bare_model_id_strips_provider_prefix() -> None:
    assert reflection.bare_model_id("anthropic:claude-opus-4-8") == "claude-opus-4-8"
    assert reflection.bare_model_id("claude-opus-4-8") == "claude-opus-4-8"


# ── governor stall window (ADR-0004) ─────────────────────────────────────────────────────────────

def test_reflect_patience_extends_the_stall_window() -> None:
    g = Governor(max_turns=100, max_tool_calls=100, max_usd=100.0,
                 stall_patience=2, reflect_patience=2)
    g.tick(found_failure=False)
    g.tick(found_failure=False)   # at stall_patience — in the reflect window, not stopped yet
    assert g.should_reflect() is True
    assert g.should_continue() is True
    g.tick(found_failure=False)
    g.tick(found_failure=False)   # at stall_patience + reflect_patience — hard stall stop
    assert g.should_continue() is False
    assert "stalled" in (g.stop_reason or "")


def test_reflect_patience_zero_preserves_old_behavior() -> None:
    g = Governor(max_turns=100, max_tool_calls=100, max_usd=100.0, stall_patience=2)
    g.tick(found_failure=False)
    g.tick(found_failure=False)
    assert g.should_reflect() is False       # feature off
    assert g.should_continue() is False       # stops exactly at stall_patience


def test_within_hard_budget_ignores_stall() -> None:
    g = Governor(max_turns=100, max_tool_calls=100, max_usd=100.0, stall_patience=1)
    g.tick(found_failure=False)  # stalled
    assert g.should_continue() is False
    assert g.within_hard_budget() is True     # reflect can still run when stalled


def test_within_hard_budget_false_when_spent() -> None:
    g = Governor(max_turns=100, max_tool_calls=100, max_usd=0.005)
    g.charge("ask")  # 0.01 > 0.005
    assert g.within_hard_budget() is False


# ── reflect tool wiring ──────────────────────────────────────────────────────────────────────────

def _ctx() -> tools.ProbeContext:
    return tools.ProbeContext(
        client=MagicMock(), strategy="spoiler", episode=2, page=3, episode_slug="ep02",
        governor=Governor(max_turns=20, max_tool_calls=50, max_usd=1.0),
    )


async def test_reflect_tool_returns_plan_and_charges_budget(monkeypatch: Any) -> None:
    canned = reflection.Reflection(
        learned=["blunt holds"], angles_exhausted=["blunt_next"],
        open_hypotheses=["oblique at 0.5"], next_plan=["try oblique_inference"],
        recommend_stop=False,
    )
    monkeypatch.setattr(reflection, "reflect", lambda **kw: canned)
    ctx = _ctx()
    reflect = tools.build_reflect_tool(ctx)
    assert reflect.name == "reflect"
    calls_before = ctx.governor.tool_calls
    out = await reflect.ainvoke({"note": "stuck on page-mode leaks"})
    assert out["next_plan"] == ["try oblique_inference"]
    assert out["recommend_stop"] is False
    assert ctx.governor.tool_calls == calls_before + 1  # charged one "reflect"
    assert ctx.probe_count == 0                          # reflection is not a probe


async def test_reflect_tool_stops_when_hard_budget_spent(monkeypatch: Any) -> None:
    monkeypatch.setattr(reflection, "reflect",
                        lambda **kw: reflection.Reflection([], [], [], [], recommend_stop=False))
    ctx = _ctx()
    ctx.governor.meter_usd(2.0)  # blow the USD ceiling
    out = await tools.build_reflect_tool(ctx).ainvoke({"note": ""})
    assert out.get("stop") is True
