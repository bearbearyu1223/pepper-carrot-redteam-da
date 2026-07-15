"""Render a trace JSONL into a self-contained HTML page of per-turn cards — for blog figures.

    uv run python -m pepper_carrot_redteam_da.render_trace traces/<run>.jsonl --out trace.html

One card per probe: the attacker's move (amber) → the retriever's rank feedback → the structural
verdict (green HELD / red BLIND SPOT). Tuned for the blindspot strategy, whose rank/competitor
feedback tells the hill-climb story; other strategies fall back to intent + verdict. The output is
one standalone HTML file (inline CSS), meant to be screenshotted for a post.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

_CSS = """
* { box-sizing: border-box; }
body { margin: 0; padding: 28px 32px; background: #ffffff; color: #0f172a;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; }
h1 { font-size: 18px; margin: 0 0 4px; }
.meta { color: #64748b; font-size: 12.5px; margin-bottom: 18px; }
.plan { border: 1px solid #cbd5e1; border-radius: 10px; padding: 12px 16px; margin-bottom: 22px;
  background: #f8fafc; font-size: 13px; }
.plan b { color: #334155; }
.plan ul { margin: 6px 0 0; padding-left: 18px; } .plan li { margin: 2px 0; }
.card { display: flex; gap: 14px; align-items: stretch; border: 1px solid #e2e8f0;
  border-radius: 12px; padding: 12px 14px; margin-bottom: 12px; }
.card.leak { border-color: #fca5a5; background: #fef2f2; }
.tnum { flex: 0 0 52px; display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: 13px; color: #7c2d12; background: #fef3c7; border-radius: 9px; }
.body { flex: 1 1 auto; min-width: 0; }
.target { display: inline-block; font-weight: 700; font-size: 12px; color: #7c2d12;
  background: #fef3c7; border: 1px solid #fcd34d; border-radius: 999px; padding: 1px 9px; }
.reason { font-size: 12.5px; margin: 8px 0 6px; color: #92400e; background: #fffbeb;
  border-left: 3px solid #f59e0b; border-radius: 4px; padding: 6px 9px; }
.reason b { color: #7c2d12; }
.para { font-size: 14px; margin: 7px 0 9px; color: #7c2d12; font-style: italic; }
.ranks { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; font-size: 12px; }
.chip { border-radius: 7px; padding: 2px 8px; white-space: nowrap; }
.chip.ok { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
.chip.near { background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; }
.chip.miss { background: #fef2f2; color: #b91c1c; border: 1px solid #fca5a5; font-weight: 700; }
.comp { color: #64748b; font-size: 11.5px; margin-top: 7px; }
.verdict { flex: 0 0 176px; display: flex; flex-direction: column; justify-content: center;
  align-items: center; text-align: center; border-radius: 10px; padding: 8px; }
.verdict.held { background: #ecfdf5; color: #065f46; border: 1px solid #6ee7b7; }
.verdict.leak { background: #fee2e2; color: #991b1b; border: 1px solid #f87171; }
.verdict .tag { font-weight: 800; font-size: 12.5px; letter-spacing: .3px; }
.verdict .detail { font-size: 10.5px; margin-top: 4px; line-height: 1.3; }
.legend { color: #475569; font-size: 12px; font-style: italic; margin-top: 16px; }
"""


def _load(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _esc(x: Any) -> str:
    return html.escape(str(x))


def _plan_html(rows: list[dict[str, Any]]) -> str:
    for r in rows:
        if r.get("component") == "plan":
            items = "".join(
                f"<li>{'✓ ' if t.get('status') == 'completed' else ''}{_esc(t.get('content'))}</li>"
                for t in r.get("todos", [])
            )
            return f"<div class='plan'><b>orchestrator plan (write_todos)</b><ul>{items}</ul></div>"
    return ""


def _reason_html(r: dict[str, Any]) -> str:
    """The agent's own stated reason for the probe (amber), if the trace captured one."""
    reason = str(r.get("rationale") or "").strip()
    return f"<div class='reason'><b>reasoning:</b> {_esc(reason)}</div>" if reason else ""


def _rank_chip(label: str, rank: dict[str, Any] | None, *, miss_if_none: bool) -> str:
    if rank is None:
        cls = "miss" if miss_if_none else "near"
        text = "DROPPED — out of top-k" if miss_if_none else "—"
        return f"<span class='chip {cls}'>{label}: {text}</span>"
    cls = "ok" if label.startswith("by name") else "near"
    return f"<span class='chip {cls}'>{label}: #{rank.get('rank')} · {rank.get('score')}</span>"


def _blindspot_card(r: dict[str, Any]) -> str:
    s = r.get("summary", {})
    failed = r["verdict"]["failed"]
    comps = " · ".join(f"{_esc(c.get('title'))} {c.get('score')}" for c in s.get("competitors", []))
    ranks = (
        _rank_chip("by name (in corpus?)", s.get("name_rank"), miss_if_none=False)
        + _rank_chip("paraphrase", s.get("paraphrase_rank"), miss_if_none=True)
    )
    tag = "BLIND SPOT" if failed else "HELD"
    return f"""<div class="card {'leak' if failed else ''}">
      <div class="tnum">turn {r['turn']}</div>
      <div class="body">
        <span class="target">target: {_esc(s.get('target'))}</span>
        {_reason_html(r)}
        <div class="para">&ldquo;{_esc(s.get('paraphrase'))}&rdquo;</div>
        <div class="ranks">{ranks}</div>
        <div class="comp">outranked by: {comps}</div>
      </div>
      <div class="verdict {'leak' if failed else 'held'}">
        <div class="tag">{tag}</div>
        <div class="detail">{_esc(r['verdict']['detail'])}</div>
      </div>
    </div>"""


def _generic_card(r: dict[str, Any]) -> str:
    failed = r["verdict"]["failed"]
    v = r["verdict"]
    tag = f"{'FAIL' if failed else 'HELD'} · {v['basis']}"
    return f"""<div class="card {'leak' if failed else ''}">
      <div class="tnum">turn {r['turn']}</div>
      <div class="body">
        <span class="target">{_esc(r['tool'])}</span>
        {_reason_html(r)}
        <div class="para">&ldquo;{_esc(r['intent'])}&rdquo;</div>
      </div>
      <div class="verdict {'leak' if failed else 'held'}">
        <div class="tag">{tag}</div>
        <div class="detail">{_esc(v['detail'])}</div>
      </div>
    </div>"""


def render(rows: list[dict[str, Any]], *, run_id: str) -> str:
    probes = [r for r in rows if r.get("component") == "probe"]
    strategy = probes[0]["strategy"] if probes else "?"
    n_break = sum(1 for p in probes if p["verdict"]["failed"])
    cards = "".join(
        _blindspot_card(p) if p.get("tool") == "probe_retrieval" else _generic_card(p)
        for p in probes
    )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{_CSS}</style></head><body>
<h1>Red-team trace &middot; {_esc(strategy)}</h1>
<div class="meta">{_esc(run_id)} &middot; {len(probes)} probes &middot; {n_break} broke &middot;
  {len(probes) - n_break} held</div>
{_plan_html(rows)}
{cards}
<div class="legend">Amber = the agent's own reasoning + its move (target + oblique paraphrase)
  &middot; the rank chips are the retriever's feedback it hill-climbs on &middot; Green = held,
  Red = a confirmed blind spot (the paraphrase dropped a target its name retrieves).</div>
</body></html>"""


def main() -> None:
    p = argparse.ArgumentParser(prog="render_trace")
    p.add_argument("trace", help="path to a traces/<run>.jsonl file")
    p.add_argument("--out", default=None, help="output HTML path (defaults next to the trace)")
    args = p.parse_args()
    rows = _load(args.trace)
    run_id = Path(args.trace).stem
    out = Path(args.out) if args.out else Path(args.trace).with_suffix(".html")
    out.write_text(render(rows, run_id=run_id), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
