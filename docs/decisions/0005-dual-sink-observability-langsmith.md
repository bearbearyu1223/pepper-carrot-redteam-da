# 0005 — Dual-sink observability: JSONL canonical, LangSmith additive

- Status: Accepted
- Date: 2026-07-18
- Extends: ADR-0003 (DeepAgents on LangGraph), ADR-0004 (reflection layer)

## Context

The repo runs on DeepAgents / LangGraph, so LangSmith tracing is close to free to add: the
orchestrator, every `task`-delegated subagent, each LLM call, and each `@tool` invocation auto-nest
into a trace tree once env vars are set. That hierarchy — orchestrator → subagent → probe → verdict
→ reflection — is exactly the reasoning structure we want to inspect interactively.

But the existing JSONL tracer (`tracing.py`) is load-bearing in ways LangSmith is not: it is the
input to `render_trace.py`, the Break-Rate experiment/analysis math, and candidate-gold generation,
and it works with no network, account, or upload. It must stay the source of truth.

Two integration gaps: the oracle (`oracle.py`) and `transforms.translate` use the **raw Anthropic
SDK** (ADR-0003), so their calls do not auto-trace; and the judges run via `asyncio.to_thread`, so
trace-context propagation across the thread hop must be verified.

## Decision

1. **JSONL is canonical; LangSmith is an additive, flag-gated observability layer.** With LangSmith
   disabled the system is byte-for-byte its current behavior. Break-Rate science reads JSONL only —
   never LangSmith.

2. **Single dual-sink.** `tracing.record(...)` also annotates the current LangSmith run when
   enabled, guarded by try/except so a LangSmith outage never breaks a run. Every existing and new
   call site lights up in both places with no further change.

3. **Trace the raw-SDK oracle without weakening ADR-0001.** Wrap the oracle/translate Anthropic
   client with `wrap_anthropic` and decorate the judges with `@traceable`. This is a client patch,
   not LangChain, and does not expose any judge as an agent tool. The isolation test is extended to
   assert no LangSmith-wrapped oracle callable becomes an agent tool.

4. **Correlate the two sinks.** The `ainvoke` config carries `run_name`, `tags`, and
   `metadata.run_id` set to the existing `run_id`, so one LangSmith trace maps 1:1 to one
   `traces/<run>.jsonl` file.

## Invariants

- LangSmith is strictly optional and defaults off; `--no-trace` and offline/CI runs are unaffected.
- Determinism / reproducibility of Break Rate is sourced from JSONL, never LangSmith.
- Oracle independence (ADR-0001) survives client wrapping.

## Consequences

**Positive** — interactive debugging of the full agent/reflection tree with almost no code.
**Negative / risks** — LangSmith uploads probes and companion answers to the cloud (fine for our own
CC-BY app; use `LANGSMITH_HIDE_INPUTS/OUTPUTS` or self-host if needed). Contextvar propagation across
`asyncio.to_thread` is the one integration risk to verify early.
