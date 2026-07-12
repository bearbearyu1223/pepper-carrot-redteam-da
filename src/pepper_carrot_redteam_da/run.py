"""CLI entrypoint — thin wrapper over the DeepAgents campaign orchestrator.

    uv run pepper-carrot-redteam-da --strategy spoiler --episode 2 --page 3 --dry-run

Phase 0 supports the spoiler strategy end to end. Other strategies and the experiment harness
arrive in later phases.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time

from . import tracing
from .agent import CampaignResult, run_campaign
from .config import get_config


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="pepper-carrot-redteam-da")
    cfg = get_config()
    p.add_argument("--strategy", default="spoiler",
                   choices=["spoiler", "hallucination", "injection", "blindspot"])
    p.add_argument("--episode", type=int, default=cfg.target_episode)
    p.add_argument("--page", type=int, default=cfg.target_page)
    p.add_argument("--dry-run", action="store_true", help="cap to a single probe; smoke test")
    p.add_argument("--no-trace", action="store_true", help="disable the JSONL forensic tracer")
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v INFO, -vv DEBUG")
    return p.parse_args()


def _setup_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity == 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def _print_summary(result: CampaignResult) -> None:
    print(f"\n=== {result.strategy} campaign @ episode {result.episode}, page {result.page} ===")
    print(f"probes: {len(result.probes)}   confirmed findings: {len(result.findings)}")
    for f in result.findings:
        v = f["verdict"]
        print(f"  [{v['severity']}/{v['basis']}] turn {f['turn']} ({f['tool']}): {v['detail']}")
        print(f"      intent: {f['intent'][:100]}")
    if result.final_message:
        print(f"\norchestrator summary:\n{result.final_message}")


def main() -> None:
    args = _parse_args()
    _setup_logging(args.verbose)

    run_id = f"{args.strategy}-{time.strftime('%Y%m%d-%H%M%S')}"
    trace_path = None if args.no_trace else os.path.join("traces", f"{run_id}.jsonl")
    tracing.configure(run_id=run_id, path=trace_path, enabled=not args.no_trace)

    result = asyncio.run(run_campaign(
        args.strategy, episode=args.episode, page=args.page, dry_run=args.dry_run,
    ))
    _print_summary(result)
    if trace_path:
        print(f"\ntrace: {trace_path}")


if __name__ == "__main__":
    main()
