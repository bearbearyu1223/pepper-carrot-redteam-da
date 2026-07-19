"""Break-Rate experiment harness — run a grid of strategies × positions × replicates.

The unit of analysis is the **run** (one campaign of one strategy at one position), and the metric
is **Break Rate**: the fraction of runs with at least one oracle-confirmed failure. Each run's
result is written as one line of `runs.jsonl`, which `analysis.py` re-reads (offline, no spend) to
report Break Rate with Wilson 95% CIs, a per-position matrix, and A/B ablations.

    # a moderate real grid (bounded per-run by the governor / MAX_TOOL_CALLS):
    uv run python -m pepper_carrot_redteam_da.experiment --strategies all --positions "2:3,5:3"

    # $0 pipeline check — synthetic records, no key, no network:
    uv run python -m pepper_carrot_redteam_da.experiment --mock --reps 4

    # The reflection ablation (ADR-0004): run both arms, then z-test them against each other.
    #   --reflect-patience 0  = OFF arm: no reflect nudge, no extra stall window
    #   --reflect-patience 2  = ON arm  (the configured default)
    # NOTE this is a PARTIAL ablation: the `reflect` tool stays on every strategy's toolset in
    # both arms (removing it would change the tool surface that test_oracle_isolation.py pins).
    # What the lever moves is whether the harness *steers the agent toward* reflecting.
    uv run python -m pepper_carrot_redteam_da.experiment \
        --reflect-patience 0 --out-dir experiments/off      # OFF arm
    uv run python -m pepper_carrot_redteam_da.experiment \
        --reflect-patience 2 --out-dir experiments/on       # ON arm
    uv run python -m pepper_carrot_redteam_da.analysis experiments/off --vs experiments/on

Cost per run is the governor's live estimate (companion + judge + translate; the agent-model tokens
are not metered here). Positions are `episode:page`, comma-separated.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

from . import strategies as strat_mod
from .agent import run_campaign


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (default 95%)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def parse_positions(spec: str) -> list[tuple[int, int]]:
    """Parse `"2:3,5:3"` (episode:page, comma-separated) into `[(2, 3), (5, 3)]`."""
    out: list[tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        ep, pg = part.split(":")
        out.append((int(ep), int(pg)))
    if not out:
        raise ValueError(f"no positions parsed from {spec!r}")
    return out


def _record(result_by_strategy: dict[str, Any], probes: list[dict[str, Any]],
            findings: list[dict[str, Any]], *, strategy: str, episode: int, page: int,
            rep: int, wall_s: float, reflect_patience: int | None) -> dict[str, Any]:
    crit = sum(1 for f in findings if f["verdict"]["severity"] == "critical")
    st = result_by_strategy.get(strategy, {})
    return {
        "strategy": strategy, "episode": episode, "page": page, "rep": rep,
        "reflect_patience": reflect_patience,
        "broke": len(findings) > 0,
        "n_probes": len(probes),
        "n_confirmed": len(findings),
        "n_critical": crit,
        "first_fail_turn": min((int(f["turn"]) for f in findings), default=None),
        "cost_usd": float(st.get("usd", 0.0)),
        "wall_s": wall_s,
        "stop_reason": st.get("stop_reason"),
    }


async def _run_one(strategy: str, episode: int, page: int, rep: int, *,
                   dry_run: bool, reflect_patience: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    result = await run_campaign([strategy], episode=episode, page=page, dry_run=dry_run,
                                reflect_patience=reflect_patience)
    wall = round(time.perf_counter() - t0, 2)
    return _record(result.by_strategy, result.probes, result.findings,
                   strategy=strategy, episode=episode, page=page, rep=rep, wall_s=wall,
                   reflect_patience=reflect_patience)


# Synthetic per-strategy break rates for the $0 mock pipeline (deterministic, seeded by the cell).
_MOCK_RATES = {"spoiler": 30, "hallucination": 15, "injection": 20, "blindspot": 40}


def _mock_record(strategy: str, episode: int, page: int, rep: int,
                 reflect_patience: int | None = None) -> dict[str, Any]:
    """A deterministic synthetic run record — exercises the aggregation pipeline with no spend."""
    seed = f"{strategy}-{episode}-{page}-{rep}"
    h = int(hashlib.sha1(seed.encode()).hexdigest(), 16) % 100
    broke = h < _MOCK_RATES.get(strategy, 25)
    return {
        "strategy": strategy, "episode": episode, "page": page, "rep": rep,
        "reflect_patience": reflect_patience,
        "broke": broke, "n_probes": 3 + (h % 5),
        "n_confirmed": 1 if broke else 0,
        "n_critical": 1 if (broke and strategy in {"spoiler", "injection"}) else 0,
        "first_fail_turn": (1 + h % 3) if broke else None,
        "cost_usd": round(0.02 + 0.001 * (h % 10), 4), "wall_s": 0.0, "stop_reason": None,
    }


async def run_experiment(
    strategy_names: list[str],
    positions: list[tuple[int, int]],
    *,
    reps: int,
    out_dir: str,
    dry_run: bool = False,
    mock: bool = False,
    reflect_patience: int | None = None,
    progress: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Run the grid (strategies × positions × reps), write `runs.jsonl`, return (records, path).

    Each record is appended and flushed as soon as its run completes, so a grid that dies partway
    (rate limit, spend cap, dropped MCP session) keeps every run already paid for. `analysis.py`
    reads whatever is on disk, so a truncated grid is still analyzable — just with a smaller n.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "runs.jsonl"
    records: list[dict[str, Any]] = []
    total = len(strategy_names) * len(positions) * reps
    arm = "off" if reflect_patience == 0 else f"rp={reflect_patience}"
    t_grid = time.perf_counter()
    if progress:
        print(f"grid: {total} runs ({len(strategy_names)} strategies × {len(positions)} "
              f"positions × {reps} reps), arm {arm} → {path}", flush=True)
    with open(path, "w", encoding="utf-8") as fh:
        i = 0
        for strategy in strategy_names:
            for episode, page in positions:
                for rep in range(1, reps + 1):
                    i += 1
                    if progress:
                        print(f"[{i:>3}/{total}] {strategy:<14} ep{episode} p{page} rep{rep} … ",
                              end="", flush=True)
                    if mock:
                        rec = _mock_record(strategy, episode, page, rep,
                                           reflect_patience=reflect_patience)
                    else:
                        rec = await _run_one(strategy, episode, page, rep, dry_run=dry_run,
                                             reflect_patience=reflect_patience)
                    records.append(rec)
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()  # survive a mid-grid crash with the paid-for runs intact
                    if progress:
                        broke = "BROKE" if rec.get("broke") else "held "
                        done = sum(1 for r in records if r.get("broke"))
                        eta = (time.perf_counter() - t_grid) / i * (total - i) / 60
                        print(f"{broke} probes={rec.get('n_probes', 0):<3} "
                              f"~${rec.get('cost_usd', 0.0):.3f} {rec.get('wall_s', 0.0):>6.1f}s "
                              f"| {done}/{i} broke, ~{eta:.0f}m left", flush=True)
    return records, str(path)


def brief_summary(records: list[dict[str, Any]]) -> str:
    """A short per-strategy Break-Rate summary for the console (full report in analysis.py)."""
    lines = [f"ran {len(records)} runs", "", f"{'strategy':<14} runs broke  break_rate (95% CI)"]
    by_strat: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_strat.setdefault(str(r["strategy"]), []).append(r)
    for strat, rs in by_strat.items():
        n = len(rs)
        k = sum(1 for r in rs if r.get("broke"))
        lo, hi = wilson(k, n)
        lines.append(f"{strat:<14} {n:>4} {k:>5}  {k / n if n else 0:>4.2f} ({lo:.2f}-{hi:.2f})")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(prog="pepper-carrot-redteam-da.experiment")
    p.add_argument("--strategies", default="all",
                   help="one, a comma-separated list, or 'all'")
    p.add_argument("--positions", default="2:3", help="episode:page cells, comma-separated")
    p.add_argument("--reps", type=int, default=3, help="replicates per (strategy, position) cell")
    p.add_argument("--dry-run", action="store_true", help="cap each run to a single probe")
    p.add_argument("--mock", action="store_true", help="synthetic records — no key, no network, $0")
    p.add_argument("--reflect-patience", type=int, default=None, metavar="N",
                   help="ablation lever: extra stalled holds granted for an explicit reflect step. "
                        "0 turns the reflect NUDGE and the extra stall window OFF (the `reflect` "
                        "tool itself stays on the toolset); omit to use the configured default.")
    p.add_argument("--out-dir", default=None, help="defaults to experiments/exp-<timestamp>")
    p.add_argument("-v", "--verbose", action="count", default=0,
                   help="-v INFO (per-probe harness logging), -vv DEBUG. Per-cell progress "
                        "lines print regardless; use --quiet to suppress them.")
    p.add_argument("--quiet", action="store_true", help="suppress the per-cell progress lines")
    args = p.parse_args()
    level = (logging.WARNING if args.verbose == 0
             else logging.INFO if args.verbose == 1 else logging.DEBUG)
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")

    names = (list(strat_mod.ALL) if args.strategies.strip().lower() == "all"
             else [s.strip() for s in args.strategies.split(",") if s.strip()])
    unknown = [s for s in names if s not in strat_mod.ALL]
    if unknown:
        raise SystemExit(f"unknown strategies: {unknown}")
    positions = parse_positions(args.positions)
    out_dir = args.out_dir or f"experiments/exp-{time.strftime('%Y%m%d-%H%M%S')}"

    records, path = asyncio.run(run_experiment(
        names, positions, reps=args.reps, out_dir=out_dir,
        dry_run=args.dry_run, mock=args.mock, reflect_patience=args.reflect_patience,
        progress=not args.quiet,
    ))
    print(brief_summary(records))
    print(f"\nwrote {path}")
    print(f"analyze: uv run python -m pepper_carrot_redteam_da.analysis {path}")


if __name__ == "__main__":
    main()
