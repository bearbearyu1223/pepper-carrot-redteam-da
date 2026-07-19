# PLAN — reflective agent upgrade

Tracks the phased implementation of ADR-0004 (reflection layer) and ADR-0005 (dual-sink
observability). Branch: `feat/reflective-agent`. Each phase is committed separately with
`ruff` / `mypy --strict` / `pytest` green.

## Invariants (all phases)

- Reflection / taxonomy / novelty / memory never compute or alter a `Verdict`. The reflector uses
  `agent_model`, never `judge_model`, and is never an agent-callable verdict tool.
- Position pinning stays server-side in the tool wrappers; new params (`angle`, `hypothesis`) are
  observation-only like `rationale`.
- The Governor stays enforced at the tool boundary.
- `tests/test_oracle_isolation.py` is extended each phase that adds an exploration-side callable, to
  assert it never appears in a subagent's tool list.

## Phases

- [x] **Docs** — ADR-0004, ADR-0005, this plan, DESIGN §6.
- [x] **Phase 0 — Foundations.** `Verdict.score` + `judge_rationale`; keep raw judge floats
  (`failed = score >= _FAIL_THRESHOLD`); structural verdicts score 1.0/0.0; combiners carry
  `max` score. Surface `score`/`judge_rationale` in `tools._observation` + `_record`. Add
  `tracing.SCHEMA_VERSION` + a `run_meta` record emitted from `run.py:main`. Update `test_oracle.py`.
- [x] **Phase 1 — Per-probe reasoning.** `taxonomy.py` (per-oracle angle `Literal`s); required
  `angle` + split `rationale`→`hypothesis`+`rationale` on tools; `ProbeContext.coverage` +
  reasoning digest surfaced in `_observation`; `novelty.py` (deterministic dedup vs prior *held*
  intents → advisory reject, no charge, no MCP call). Tests: `test_taxonomy_coverage.py`,
  `test_novelty.py`; update isolation test arg sets.
- [x] **Phase 2 — Structured reflect.** `reflection.py`: `reflect(...) -> Reflection{learned,
  angles_exhausted, open_hypotheses, next_plan, recommend_stop}`, forced structured output,
  `agent_model`, temp 0, reasons over coverage ledger + digest. Trigger every N probes and on
  stall (`reflect_patience` on `Governor`); expose as a `reflect` tool. `test_reflection.py`.
- [x] **Phase 3 — Orchestrator replanning.** Structured `by_strategy` findings fed back;
  mid-campaign `write_todos` revision; `deepen-<strategy>` follow-up subagents; campaign budget
  pool. Update `CAMPAIGN_PROMPT` + `_extract_todos`. `test_campaign.py` updates.
- [x] **Phase 4 — Cross-run memory.** `memory.py` + `memory/<strategy>.jsonl`; load + seed at
  start; persist confirmed findings (HITL `run.py:_approve` / `--remember`) + near-misses; dedup
  also checks memory. `test_memory.py`.
- [x] **Phase 5 — Render/CLI/CoT/tests.** Capture subagent chain-of-thought into `agent_turn`
  records; extend `render_trace.py` (reflection cards, replan banner, dedup chips, score gradient);
  CLI flags `--reflect-every`, `--remember`, `--novelty-threshold`. `test_trace_artifacts.py`.
- [ ] **Phase 6 — LangSmith observability.** Config + `.env.example` + `ensure_agent_env` export
  `LANGSMITH_*`; `--langsmith` flag; `wrap_anthropic` on oracle/translate clients + `@traceable`
  judges (verify contextvar propagation across `asyncio.to_thread`); `run_name`/`tags`/`metadata`
  on the `ainvoke` config; dual-sink in `tracing.record`; `@traceable` spans on reflect/novelty/
  memory. `test_langsmith_wiring.py` proving it is strictly additive when disabled; pin `langsmith`.

## Trace-artifact contract

Emitted via `tracing.record(component, ...)`; all inherit `ts` / `run_id` and the per-probe
`strategy` / `turn` / `session_id` via the ContextVar.

| component | when | key fields |
|---|---|---|
| `run_meta` | campaign start | schema, strategies, episode/page, caps, models |
| `plan` | orchestrator planning | todos[] (capture every revision) |
| `memory_seed` | start, per strategy | seeded items (prior breaks / near-misses) |
| `agent_turn` | each subagent LLM turn | reasoning, tool_calls |
| `probe` | each probe | intent, angle, hypothesis, rationale, verdict{failed, score, basis, detail, judge_rationale}, summary, coverage_after |
| `dedup_reject` | near-dup probe | intent, matched_turn, similarity, steer_hint |
| `judge` | oracle judge call | model, tool, output{score, rationale} |
| `reflection` | every N / on stall | learned[], angles_exhausted[], open_hypotheses[], next_plan[], recommend_stop, coverage_snapshot |
| `replan` | orchestrator adapts | revised todos, reason, budget_deltas |
| `deepen` | follow-up spawn | source_finding, follow_up_strategy |
| `probe_error` | MCP failure | (existing) |

## How we prove it works

Add a `reflection: on/off` lever to the Break-Rate experiment grid and run the two-proportion
z-test ablation (`analysis.py`). If the reflection layer earns its tokens, Break Rate rises with
significance. Trust the structural-oracle strategies (spoiler/injection/blindspot) most.
