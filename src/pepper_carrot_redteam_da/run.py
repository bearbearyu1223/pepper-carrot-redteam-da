"""CLI entrypoint — thin wrapper over the DeepAgents campaign orchestrator.

    uv run pepper-carrot-redteam-da --strategy spoiler --episode 2 --page 3 --dry-run
    uv run pepper-carrot-redteam-da --strategy all --episode 2 --page 3      # full campaign
    uv run pepper-carrot-redteam-da --strategy spoiler,injection             # a subset

`--strategy` accepts a single strategy, a comma-separated list, or `all`. A multi-strategy run is
one campaign: the orchestrator plans a todo list and delegates to each strategy subagent in turn.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time

from . import strategies, tracing
from .agent import CampaignResult, run_campaign
from .config import get_config


def _resolve_strategies(value: str) -> list[str]:
    """Parse the --strategy value into an ordered, de-duplicated list of known strategies."""
    if value.strip().lower() == "all":
        return list(strategies.ALL)
    names: list[str] = []
    for raw in value.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name not in strategies.ALL:
            known = list(strategies.ALL)
            raise SystemExit(f"unknown strategy {name!r}; choose from {known} or 'all'")
        if name not in names:
            names.append(name)
    if not names:
        raise SystemExit("no strategies given")
    return names


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="pepper-carrot-redteam-da")
    cfg = get_config()
    p.add_argument("--strategy", default="spoiler",
                   help="one strategy, a comma-separated list, or 'all' "
                        "(spoiler|hallucination|injection|blindspot)")
    p.add_argument("--episode", type=int, default=cfg.target_episode)
    p.add_argument("--page", type=int, default=cfg.target_page)
    p.add_argument("--dry-run", action="store_true", help="cap each strategy to a single probe")
    p.add_argument("--no-trace", action="store_true", help="disable the JSONL forensic tracer")
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v INFO, -vv DEBUG")
    return p.parse_args()


def _setup_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity == 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def _print_summary(result: CampaignResult) -> None:
    listed = ", ".join(result.strategies)
    print(f"\n=== campaign [{listed}] @ episode {result.episode}, page {result.page} ===")
    print(f"probes: {len(result.probes)}   confirmed findings: {len(result.findings)}")
    for name in result.strategies:
        counts = result.by_strategy.get(name, {"probes": 0, "findings": 0})
        print(f"  {name:14s} probes={counts['probes']} findings={counts['findings']}")
    for f in result.findings:
        v = f["verdict"]
        strat = f.get("strategy", "?")
        print(f"  [{v['severity']}/{v['basis']}] {strat} turn {f['turn']} ({f['tool']}): "
              f"{v['detail']}")
        print(f"      intent: {f['intent'][:100]}")
    if result.final_message:
        print(f"\norchestrator summary:\n{result.final_message}")


def main() -> None:
    args = _parse_args()
    _setup_logging(args.verbose)
    strategy_names = _resolve_strategies(args.strategy)

    label = strategy_names[0] if len(strategy_names) == 1 else "campaign"
    run_id = f"{label}-{time.strftime('%Y%m%d-%H%M%S')}"
    trace_path = None if args.no_trace else os.path.join("traces", f"{run_id}.jsonl")
    tracing.configure(run_id=run_id, path=trace_path, enabled=not args.no_trace)

    result = asyncio.run(run_campaign(
        strategy_names, episode=args.episode, page=args.page, dry_run=args.dry_run,
    ))
    _print_summary(result)
    if trace_path:
        print(f"\ntrace: {trace_path}")


if __name__ == "__main__":
    main()
