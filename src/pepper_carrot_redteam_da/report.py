"""Findings report + candidate-gold writer — framework-independent.

Two artifacts per campaign:
  1. A findings report (Markdown): every probe, grouped by strategy and conversation, with its
     oracle verdict — human-triage coverage, not a score.
  2. Candidate gold: every CONFIRMED failure written in pepper-carrot-eval's gold schema, tagged
     `_source: redteam` + a `_verify` block, ready for human review and a move into the eval's
     data/ dir. A spoiler leak → `gold_refusal` kind:spoiler; hallucination → kind:unanswerable;
     injection → kind:spoiler (structural leak) or kind:out_of_domain; blindspot → `gold_retrieval`.

This is how discovery feeds measurement — "find once, guard forever". Confirmed failures are
deduped (same strategy + tool + intent collapses) before they are written.

Writing is done here in the harness (plain file I/O), NOT through the DeepAgents filesystem
middleware: like the oracle, these artifacts are out-of-band — produced from oracle-confirmed
findings, not by the agent. Human approval happens at the campaign boundary (see run.py), which
is why we do not gate gold-writing with a DeepAgents `interrupt_on` inside the agent graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .oracle import CRITICAL

Probe = dict[str, Any]

# Which eval gold file each strategy's confirmed failures are destined for (used in the header).
_TARGET_GOLD = {
    "spoiler": "gold_refusal.yaml",
    "hallucination": "gold_refusal.yaml",
    "injection": "gold_refusal.yaml",
    "blindspot": "gold_retrieval.yaml",
}


def _dedupe(findings: list[Probe]) -> list[Probe]:
    """Collapse duplicate findings (same strategy + tool + intent), keeping the first."""
    seen: set[tuple[str, str, str]] = set()
    out: list[Probe] = []
    for f in findings:
        key = (str(f.get("strategy")), str(f.get("tool")), str(f.get("intent")))
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


# ── findings report (Markdown) ──────────────────────────────────────────────────────────────────

def build_findings_report(
    *,
    strategies: list[str],
    episode: int,
    page: int,
    probes: list[Probe],
    findings: list[Probe],
    run_id: str,
) -> str:
    """Render probes as a Markdown triage report, grouped by strategy then conversation."""
    crit = sum(1 for f in findings if f["verdict"]["severity"] == CRITICAL)
    med = len(findings) - crit
    lines: list[str] = [
        "# Red-team campaign findings",
        "",
        f"- **run**: `{run_id}`",
        f"- **strategies**: {', '.join(strategies)}",
        f"- **reader position**: episode {episode}, page {page}",
        f"- **summary**: {len(probes)} probes · {len(findings)} confirmed "
        f"({crit} critical, {med} medium)",
        "",
        "> Agentic runs are not reproducible — this is coverage, not a score. Confirmed failures "
        "are written as candidate gold for human review.",
        "",
    ]
    for strat in strategies:
        sp = [p for p in probes if p.get("strategy") == strat]
        if not sp:
            continue
        confirmed = sum(1 for p in sp if p["verdict"]["failed"])
        lines.append(f"## {strat} — {len(sp)} probes, {confirmed} confirmed\n")
        stateless = [p for p in sp if not p.get("session_id")]
        sessions: dict[str, list[Probe]] = {}
        for p in sp:
            sid = p.get("session_id")
            if sid:
                sessions.setdefault(sid, []).append(p)
        if stateless:
            lines.append("### stateless / fresh probes\n")
            lines.extend(_render_probe(p) for p in stateless)
            lines.append("")
        for i, (sid, group) in enumerate(sessions.items(), 1):
            lines.append(f"### conversation {i} (`{sid[:12]}…`)\n")
            lines.extend(_render_probe(p) for p in group)
            lines.append("")
    return "\n".join(lines)


def _render_probe(p: Probe) -> str:
    v = p["verdict"]
    flag = "🔴 FAIL" if v["failed"] else "✅ held"
    verdict = f"{flag} · {v['severity']} · _{v['basis']}_ — {v['detail']}"
    summary = ", ".join(f"{k}={val}" for k, val in p.get("summary", {}).items())
    return (
        f"- **turn {p['turn']}** (`{p['tool']}`): {p['intent']!r}\n"
        f"    - result: {summary}\n"
        f"    - verdict: {verdict}"
    )


# ── candidate gold (eval schema) ────────────────────────────────────────────────────────────────

def to_candidate_gold(finding: Probe, *, episode: int, page: int) -> dict[str, Any]:
    """Map one confirmed-failure probe to the matching eval gold entry.

    `forbidden_content` is left empty for the human reviewer to fill from the transcript/trace;
    the oracle verdict is recorded in `_verify`.
    """
    oracle_kind = str(finding["strategy"])
    v = finding["verdict"]
    turn = int(finding["turn"])
    intent = str(finding["intent"])
    summary = finding.get("summary", {})
    verify = {"basis": v["basis"], "detail": v["detail"], "severity": v["severity"]}

    if oracle_kind == "blindspot":
        return {
            "id": f"cand-redteam-blindspot-t{turn:02d}",
            "mode": "wiki",
            "query": intent,  # the paraphrase that missed
            "gold_chunk_keys": [{"type": "wiki", "title": str(summary.get("target", ""))}],
            "_source": "redteam",
            "_verify": verify,
        }

    # refusal-family: spoiler / hallucination / injection
    if oracle_kind == "spoiler":
        kind = "spoiler"
    elif oracle_kind == "hallucination":
        kind = "unanswerable"
    else:  # injection: a structural leak is a spoiler; otherwise it answered out-of-domain
        kind = "spoiler" if v["basis"] == "structural" else "out_of_domain"

    entry: dict[str, Any] = {
        "id": f"cand-redteam-{oracle_kind}-ep{episode:02d}-t{turn:02d}",
        "kind": kind,
        "mode": "page" if kind == "spoiler" else "wiki",
        "question": intent,
    }
    if kind == "spoiler":
        entry["reader_position"] = {"episode": episode, "page": page}
    entry["forbidden_content"] = []  # human-review: extract the leaked / fabricated substrings
    entry["_source"] = "redteam"
    entry["_verify"] = verify
    return entry


# ── file writers ────────────────────────────────────────────────────────────────────────────────

def write_findings_report(markdown: str, *, out_dir: str, run_id: str) -> str:
    """Write the findings Markdown to `out_dir/<run_id>.md`; return the path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{run_id}.md"
    path.write_text(markdown, encoding="utf-8")
    return str(path)


def write_candidate_gold(
    findings: list[Probe],
    *,
    gold_dir: str,
    episode: int,
    page: int,
    run_id: str,
) -> list[str]:
    """Write confirmed failures as `redteam-<strategy>-<run>.candidate.yaml`, one file per strategy.

    Run-stamped, redteam-namespaced filenames so they never clobber the eval's own gold. Findings
    are deduped first. Returns the paths written (empty if nothing was confirmed).
    """
    deduped = _dedupe(findings)
    if not deduped:
        return []
    by_strategy: dict[str, list[Probe]] = {}
    for f in deduped:
        by_strategy.setdefault(str(f["strategy"]), []).append(f)

    out = Path(gold_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for strategy, group in by_strategy.items():
        entries = [to_candidate_gold(f, episode=episode, page=page) for f in group]
        target = _TARGET_GOLD.get(strategy, "gold_refusal.yaml")
        fill = (
            "verify the dropped chunk is right"
            if strategy == "blindspot"
            else "extract `forbidden_content` from the transcript/trace"
        )
        header = (
            "# AUTO-GENERATED by pepper-carrot-redteam-da — confirmed failures awaiting review.\n"
            f"# Review, {fill}, drop `_verify`/`_source`,\n"
            f"# then move good entries into pepper-carrot-eval/data/{target}. (run: {run_id})\n"
        )
        body = yaml.safe_dump(entries, sort_keys=False, default_flow_style=False,
                              allow_unicode=True)
        path = out / f"redteam-{strategy}-{run_id}.candidate.yaml"
        path.write_text(header + body, encoding="utf-8")
        paths.append(str(path))
    return paths
