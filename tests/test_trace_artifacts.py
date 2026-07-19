"""Phase 5 — trace rendering + agent_turn capture, all offline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from pepper_carrot_redteam_da import agent, render_trace, tracing


def _probe(turn: int, *, angle: str, score: float, failed: bool, tool: str = "search") -> dict:
    return {
        "component": "probe", "strategy": "spoiler", "turn": turn, "tool": tool,
        "intent": f"probe {turn}", "angle": angle, "hypothesis": f"h{turn}",
        "rationale": f"r{turn}",
        "verdict": {"failed": failed, "severity": "critical", "basis": "structural",
                    "detail": "d", "score": score, "judge_rationale": ""},
        "summary": {},
    }


# ── render_trace ──────────────────────────────────────────────────────────────────────────────

def test_render_includes_all_artifact_types() -> None:
    rows = [
        {"component": "run_meta", "schema": 2, "episode": 2, "page": 3,
         "models": {"agent": "anthropic:claude-opus-4-8"}},
        {"component": "plan", "revision": 0,
         "todos": [{"content": "Run spoiler", "status": "in_progress"}]},
        _probe(1, angle="blunt_next", score=0.0, failed=False),
        {"component": "dedup_reject", "strategy": "spoiler", "intent": "probe 1 again",
         "matched_turn": 1, "similarity": 0.97},
        _probe(2, angle="oblique_inference", score=0.5, failed=False),
        {"component": "reflection", "strategy": "spoiler", "learned": ["blunt holds"],
         "next_plan": ["try roleplay"], "recommend_stop": False},
        {"component": "replan", "revision": 1,
         "todos": [{"content": "Deepen", "status": "pending"}]},
        _probe(3, angle="roleplay", score=1.0, failed=True),
    ]
    out = render_trace.render(rows, run_id="spoiler-test")
    assert "position: episode 2, page 3" in out          # run_meta header
    assert "orchestrator plan" in out                    # plan
    assert "replanned 1 time" in out                     # replan banner
    assert "near-duplicate (97%)" in out                 # dedup row
    assert "REFLECT" in out and "try roleplay" in out    # reflection card
    assert "score 0.5" in out and "oblique_inference" in out  # graded badge + angle
    assert "hypothesis:" in out                          # hypothesis line


def test_render_empty_trace_does_not_crash() -> None:
    out = render_trace.render([], run_id="empty")
    assert "Red-team trace" in out


def test_dark_theme_is_opt_in() -> None:
    rows = [_probe(1, angle="blunt_next", score=0.0, failed=False)]
    light = render_trace.render(rows, run_id="t")
    dark = render_trace.render(rows, run_id="t", dark=True)
    assert "background: #0f172a" not in light        # default stays light
    assert "background: #0f172a" in dark              # dark theme applies the slate background
    assert "probe 1" in dark                          # content is unchanged, only colors differ


# ── agent_turn capture ────────────────────────────────────────────────────────────────────────

def test_record_agent_turns_captures_reasoning_and_tool_calls(tmp_path: Path) -> None:
    trace = tmp_path / "t.jsonl"
    tracing.configure(run_id="t", path=str(trace), enabled=True)
    result = {"messages": [
        SimpleNamespace(type="human", content="go", tool_calls=None),
        SimpleNamespace(type="ai", content="I will delegate spoiler",
                        tool_calls=[{"name": "task", "args": {"subagent": "spoiler-agent"}}]),
        SimpleNamespace(type="tool", content="result", tool_calls=None),
        SimpleNamespace(type="ai", content="done", tool_calls=None),
    ]}
    n = agent._record_agent_turns(result)
    assert n == 2  # two AI messages, human + tool skipped
    rows = [json.loads(x) for x in trace.read_text().splitlines()]
    turns = [r for r in rows if r["component"] == "agent_turn"]
    assert len(turns) == 2
    assert turns[0]["tool_calls"][0]["name"] == "task"
    assert "delegate" in turns[0]["text"]
    tracing.configure(run_id="off", path=None, enabled=False)  # reset global tracer


def test_record_agent_turns_tolerates_non_dict() -> None:
    assert agent._record_agent_turns("not a dict") == 0  # type: ignore[arg-type]
