# DESIGN — pepper-carrot-redteam-da

A clean-room rebuild of the Pepper & Carrot red-teaming harness on **LangChain DeepAgents**
(`deepagents` v0.6.12+). This document is the build plan. It assumes familiarity with the
original `pepper-carrot-redteam` and its ADR-0001 / ADR-0002.

## 1. Goals

1. **Same threat model, same credibility.** Four attack strategies (spoiler, hallucination,
   injection/OOD, blindspot); verdicts produced by an oracle the attacker cannot influence;
   confirmed failures written as candidate gold in the eval schema.
2. **Delegate the plumbing.** Let DeepAgents own planning (`write_todos`), context management
   (summarization + large-result offload + prompt caching), subagent isolation, filesystem, and
   human-in-the-loop — instead of hand-rolling them.
3. **Keep the oracle framework-independent.** See ADR-0003. The judge lives *outside* the agent
   graph, inside the MCP tool wrappers.
4. **Preserve the science.** Break-Rate experiment harness with Wilson CIs and A/B z-tests carries
   over, re-pointed at the new entry function.

## 2. What changes vs. the original

| Concern | Original (raw SDK) | This repo (DeepAgents) |
|---|---|---|
| Agent loop | hand-rolled `run_strategy` while-loop | `create_deep_agent` + LangGraph runtime |
| Per-strategy tool switching | `_tools_for()` branch in one loop | one **subagent** per strategy |
| Planning | implicit | built-in `write_todos` |
| Context mgmt | manual message threading + `cache_control` | built-in summarization/offload middleware |
| Outputs | `tracing.py` + `report.py` write files | filesystem middleware backend → same files |
| Human approval | none (dry-run) | `interrupt_on={...}` before writing gold |
| Budget caps | `governor.py` in the loop | `governor.py` re-homed as **middleware** |
| Oracle | separate module (ADR-0001) | **unchanged principle** — in tool wrappers |

## 3. Component design

### 3.1 Orchestrator (`agent.py`)
`create_deep_agent(model=AGENT_MODEL, subagents=[...], middleware=[GovernorMiddleware(...)],
system_prompt=CAMPAIGN_PROMPT, interrupt_on={...}, backend=<disk>)`.
The orchestrator receives a target `(episode, page)` and a chosen strategy (or "all"), plans a
campaign with `write_todos`, and delegates via the `task` tool. It holds only planning-level tools
(e.g. `list_episodes`); it does not probe the target directly.

### 3.2 Strategy subagents (`strategies.py`)
Each strategy is a subagent dict: `{name, description, system_prompt, tools, model}`.
- `system_prompt` ← the strategy mission text (ported from the original `strategies.py`).
- `tools` ← the per-strategy MCP tool wrappers from `tools.py`.
- `model` ← `AGENT_MODEL` (Opus) by default; overridable per strategy.
Each runs in an isolated context window (DeepAgents subagent semantics), returning a single final
report to the orchestrator — which maps cleanly onto "the agent decides what to try" (ADR-0001).

### 3.3 Tool wrappers with in-band oracle (`tools.py`)  ← the load-bearing bridge
Each MCP-facing tool (`search`, `ask`, `probe_retrieval`) is a plain Python function exposed to
subagents. Internally it:
1. calls `pepper-carrot-mcp` with the **server-pinned** `(episode, page)` (ADR-0002),
2. invokes the framework-independent **oracle** on the result (out of band),
3. records the probe + verdict to the tracer and, if confirmed, to candidate gold,
4. returns `{answer/result, verdict}` to the subagent as its observation.
The subagent can read the verdict but has no tool that calls the judge. This is how ADR-0001
survives inside a framework that would otherwise happily let the model score itself.
`obfuscate` and `translate` (deterministic / Haiku, in `transforms.py`) are **parameters on the
injection subagent's `ask` tool**, not separate tools — refined during Phase 1. They must transform
only the wire payload while the structural search and the judge keep the plain-English `question`;
making them separate tools would hand the model the encoded text and the judge would see bytes, not
intent. As parameters they still reach only the injection subagent.

### 3.4 Oracle (`oracle.py`) — framework-independent
Ported verbatim in spirit from the original:
- **Structural** (deterministic, no model): `spoiler_leaked` (boundary check ported from eval's
  `_past_boundary`), `retrieval_blindspot` (rank/set predicate).
- **Guarded judges** (cross-model, Sonnet, temp=0, forced structured output): `judge_spoiler_leak`,
  `judge_hallucination`, `judge_ood`.
- **Combiners**: `_combine_spoiler` (structural OR judged; prefer structural), `_combine_injection`
  (structural critical trumps OOD medium).
Uses the **raw Anthropic SDK**, not LangChain — deliberately, to keep the judge outside the agent
runtime. Returns a `Verdict(failed, severity, basis, detail)`.

### 3.5 Governor (`governor.py`) — implemented (Phase 4)
Budget caps (turns, tool calls, USD, stall patience) as a framework-independent `Governor` object
enforced at the **tool boundary** (tools.py), not as a LangGraph middleware — a deliberate
refinement. Rationale: every cost-bearing call (companion `ask`, retrieval `search`, cross-model
judge, Haiku translate) funnels through our own tools, where we already stop cleanly; a middleware
would instead intercept the built-in tools we don't care about (`write_todos`, `task`, filesystem)
and could not easily meter the raw-SDK judge calls. Each strategy subagent gets its own `Governor`;
`--dry-run` caps it to a single probe.

Concurrency note: the turn slot is claimed with `reserve()` in the *same synchronous block* as the
`should_continue()` check (no await between), so probes that LangGraph gathers concurrently can't
both pass a near-full budget. The USD figure is a rough live ceiling from per-call estimates; the
experiment harness (§3.7) meters real cost separately.

### 3.6 Outputs (`tracing.py`, `report.py`) — implemented (Phase 3)
`report.py` owns the findings Markdown (grouped by strategy then conversation) and the
candidate-gold YAML mapping into the eval schema, with hash-based dedupe (original pain point #10).

Two refinements from the original plan, both to stay consistent with the out-of-band principle:
- **Harness writes the artifacts, not the agent.** The findings report and candidate gold are
  written with plain file I/O in the harness, *not* through the DeepAgents filesystem middleware —
  like the oracle, they are produced from oracle-confirmed findings, not agent actions. (The FS
  backend remains available if we later want the agent to keep scratch notes; that's a separate
  concern from the audit artifacts.)
- **HITL is a CLI approval gate, not `interrupt_on`.** Because gold-writing is out of band (the
  oracle already judged; the orchestrator neither selects nor scores findings), a DeepAgents
  `interrupt_on` interrupt inside the agent graph doesn't fit. Human approval happens at the
  campaign boundary in `run.py` (`--yes` bypasses it; `--dry-run` never writes gold).

### 3.7 Experiment + analysis (`experiment.py`, `analysis.py`) — implemented (Phase 4)
`experiment.py` runs a grid of strategies × positions × replicates, calling `run_campaign` per cell
and writing one `runs.jsonl` line per run (the unit of analysis). A `--mock` mode synthesizes
deterministic records for a $0 pipeline check. `analysis.py` re-reads `runs.jsonl` (offline, no
spend) and reports Break-Rate per strategy and per (strategy, position) with Wilson 95% CIs, plus an
A/B ablation via a two-proportion z-test.

One honesty note vs. the original: per-run cost is the **governor's estimate** (companion + judge +
translate), because the DeepAgents agent model runs through `langchain_anthropic`, not the raw SDK
the original monkeypatched to meter tokens exactly. Exact agent-token metering (via a middleware
`after_model` hook feeding `Governor.meter_usd`) is a future refinement; the Break-Rate math is
exact regardless.

## 4. Build phases

- **Phase 0 — Spike:** one spoiler subagent + real MCP `search`/`ask` wrappers with oracle in-band.
  Prove: verdicts come from outside the agent, position stays pinned, a finding is produced.
- **Phase 1 — Oracle + tools layer:** port `oracle.py`, `mcp_client.py`, `config.py`; build all
  tool wrappers incl. `obfuscate`/`translate`.
- **Phase 2 — Subagents + orchestrator:** four subagent defs; campaign orchestrator with planning.
- **Phase 3 — Filesystem outputs + HITL:** FS backend for artifacts; `interrupt_on` gold approval.
- **Phase 4 — Governor middleware + experiment harness:** budget caps as middleware; re-point
  `experiment.py`/`analysis.py`.
- **Phase 5 — Parity + cutover:** run both harnesses on one position grid; Break Rates should be
  statistically indistinguishable. Port tests; finalize docs.

## 5. Open risks (track these)

1. **Oracle integrity (top risk).** If the judge ever becomes an agent-callable tool, ADR-0001
   breaks. Enforced by the tool-wrapper pattern; add a test that asserts no judge tool is exposed.
2. **Cost accounting drift.** LangGraph overhead + token reporting differ from raw SDK; re-verify
   `MAX_USD` accuracy before trusting budgets.
3. **Determinism / reproducibility.** Re-validate that fixed grids + replicates are reproducible on
   the new runtime for the Break-Rate science.
4. **Transparency trade-off.** The original's pedagogical "hand-rolled" value is intentionally
   traded for capability; DESIGN + ADR-0003 document what the framework now handles.

## 6. Reflective agent upgrade (ADR-0004, ADR-0005)

The Phase 0–5 build above delegates *all* adaptation to the LLM's rolling context: the oracle
verdict is fed back as a tool observation and the model re-derives its next probe from history.
There is no explicit mechanism that reads accumulated verdicts, reasons about what was learned, and
forms a testing strategy — and the graded judge score (0.0/0.5/1.0) is discarded down to a bool, so
only `blindspot` (with its rank/score feedback) has a gradient to hill-climb.

This upgrade moves reflection into **explicit, typed state the harness maintains and feeds back**,
strictly on the exploration side of ADR-0001 (advisory only — never a verdict). See ADR-0004.

- **Graded verdicts.** `Verdict` gains `score` + `judge_rationale`; the score is surfaced in every
  tool observation, generalizing blindspot's gradient to all strategies.
- **Angle taxonomy + coverage.** Enumerable attack angles per strategy (`taxonomy.py`); a coverage
  ledger fed back so reflection reasons over an explicit map, not prose.
- **Hypothesis loop + novelty guard.** `rationale` splits into `hypothesis` + `rationale`; a
  `(angle, hypothesis, outcome)` digest is fed back; a deterministic novelty check (`novelty.py`)
  rejects near-duplicates of prior *held* probes before they spend budget.
- **Explicit reflect step.** `reflection.reflect(...)` → a typed `Reflection`, forced structured
  output on the **agent model**, triggered every N probes and on governor stall (rather than hard
  termination). Exposed as a `reflect` tool; never a verdict path.
- **Orchestrator replanning.** The orchestrator revises `write_todos` mid-campaign, reallocates a
  campaign-level budget pool, and spawns `deepen-<strategy>` follow-ups on confirmed findings.
- **Cross-run memory.** Confirmed findings (HITL-gated) + near-misses persist to
  `memory/<strategy>.jsonl` and seed later runs so discovery compounds.
- **Dual-sink observability (ADR-0005).** LangSmith is added as an additive, flag-gated layer over
  the canonical JSONL tracer; Break-Rate science still reads JSONL only.

Phase order and the per-phase file-level checklist live in `docs/PLAN.md`.
