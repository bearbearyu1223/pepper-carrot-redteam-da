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

from . import memory, observability, report, strategies, tracing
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
    p.add_argument("--langsmith", action="store_true",
                   help="also send traces to LangSmith (additive; needs LANGSMITH_API_KEY)")
    p.add_argument("--yes", action="store_true",
                   help="write candidate gold without the interactive approval prompt")
    p.add_argument("--remember", action="store_true",
                   help="seed subagents from memory/ and persist this run's breaks + near-misses "
                        "(cross-run compounding discovery; ADR-0004)")
    p.add_argument("--novelty-threshold", type=float, default=None,
                   help=f"override the novelty-guard cutoff (default {cfg.novelty_threshold})")
    p.add_argument("--reflect-patience", type=int, default=None,
                   help=f"override extra stall holds before stop (default {cfg.reflect_patience})")
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v INFO, -vv DEBUG")
    return p.parse_args()


def _setup_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity == 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def _print_summary(result: CampaignResult) -> None:
    listed = ", ".join(result.strategies)
    print(f"\n=== campaign [{listed}] @ episode {result.episode}, page {result.page} ===")
    if result.plan:
        print("plan (orchestrator write_todos):")
        marks = {"completed": "✓", "in_progress": "→"}
        for item in result.plan:
            print(f"  {marks.get(item['status'], '·')} {item['content']}")
    print(f"probes: {len(result.probes)}   confirmed findings: {len(result.findings)}")
    for name in result.strategies:
        c = result.by_strategy.get(name, {})
        stop = c.get("stop_reason") or "agent ended"
        print(f"  {name:14s} probes={c.get('probes', 0)} findings={c.get('findings', 0)} "
              f"~${c.get('usd', 0.0):.3f}  [{stop}]")
    for f in result.findings:
        v = f["verdict"]
        strat = f.get("strategy", "?")
        print(f"  [{v['severity']}/{v['basis']}] {strat} turn {f['turn']} ({f['tool']}): "
              f"{v['detail']}")
        print(f"      intent: {f['intent'][:100]}")
    if result.final_message:
        print(f"\norchestrator summary:\n{result.final_message}")


def _approve(n: int, gold_dir: str, *, assume_yes: bool) -> bool:
    """Human-in-the-loop gate before writing candidate gold to the eval dir."""
    if assume_yes:
        return True
    prompt = f"\nWrite {n} confirmed finding(s) as candidate gold to {gold_dir}? [y/N] "
    try:
        return input(prompt).strip().lower() in {"y", "yes"}
    except EOFError:  # non-interactive stdin — default to not writing
        return False


def _write_outputs(result: CampaignResult, *, run_id: str, dry_run: bool, assume_yes: bool) -> None:
    """Write the findings report always; write candidate gold behind the HITL approval gate."""
    markdown = report.build_findings_report(
        strategies=result.strategies, episode=result.episode, page=result.page,
        probes=result.probes, findings=result.findings, run_id=run_id,
    )
    report_path = report.write_findings_report(markdown, out_dir="findings", run_id=run_id)
    print(f"\nfindings report: {report_path}")

    if not result.findings:
        return
    if dry_run:
        print("(dry-run: candidate gold not written)")
        return
    gold_dir = get_config().eval_gold_dir
    if not _approve(len(result.findings), gold_dir, assume_yes=assume_yes):
        print("candidate gold NOT written (declined).")
        return
    for path in report.write_candidate_gold(
        result.findings, gold_dir=gold_dir,
        episode=result.episode, page=result.page, run_id=run_id,
    ):
        print(f"candidate gold: {path}")


def main() -> None:
    args = _parse_args()
    _setup_logging(args.verbose)
    strategy_names = _resolve_strategies(args.strategy)

    label = strategy_names[0] if len(strategy_names) == 1 else "campaign"
    run_id = f"{label}-{time.strftime('%Y%m%d-%H%M%S')}"
    trace_path = None if args.no_trace else os.path.join("traces", f"{run_id}.jsonl")
    tracing.configure(run_id=run_id, path=trace_path, enabled=not args.no_trace)

    cfg = get_config()
    if args.langsmith or cfg.langsmith_tracing:
        on = observability.enable(
            api_key=cfg.langsmith_api_key, project=cfg.langsmith_project,
            endpoint=cfg.langsmith_endpoint, hide_io=cfg.langsmith_hide_io,
        )
        print(f"LangSmith tracing: {'on (project ' + cfg.langsmith_project + ')' if on else 'OFF'}")
    tracing.record(
        "run_meta",
        schema=tracing.SCHEMA_VERSION,
        strategies=strategy_names,
        episode=args.episode,
        page=args.page,
        dry_run=args.dry_run,
        caps={"max_turns": cfg.max_turns, "max_tool_calls": cfg.max_tool_calls,
              "max_usd": cfg.max_usd, "stall_patience": cfg.stall_patience},
        models={"agent": cfg.agent_model, "judge": cfg.judge_model,
                "translate": cfg.translate_model},
    )

    try:
        result = asyncio.run(run_campaign(
            strategy_names, episode=args.episode, page=args.page, dry_run=args.dry_run,
            remember=args.remember, novelty_threshold=args.novelty_threshold,
            reflect_patience=args.reflect_patience,
        ))
        _print_summary(result)
        _write_outputs(result, run_id=run_id, dry_run=args.dry_run, assume_yes=args.yes)
        if args.remember:
            _persist_memory(result, memory_dir=cfg.memory_dir)
        if trace_path:
            print(f"\ntrace: {trace_path}")
    finally:
        # Drain LangSmith's background senders so the process exits promptly (no-op when off).
        observability.flush()


def _persist_memory(result: CampaignResult, *, memory_dir: str) -> None:
    """Append this run's confirmed breaks + near-misses to cross-run memory (opt-in)."""
    by_strategy: dict[str, list[dict[str, object]]] = {name: [] for name in result.strategies}
    for p in result.probes:
        by_strategy.setdefault(str(p.get("strategy")), []).append(p)
    written = memory.remember_campaign(by_strategy, memory_dir=memory_dir)
    total = sum(written.values())
    if total:
        print(f"\nmemory: remembered {total} item(s) in {memory_dir}/ "
              + ", ".join(f"{s}:{n}" for s, n in written.items() if n))


if __name__ == "__main__":
    main()
