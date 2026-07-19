# Reading Guide

How to read this codebase so the architecture clicks. Read it in the order the **one idea** flows —
*DeepAgents drives exploration, but the oracle judges out-of-band where the agent can't touch it* —
not alphabetically.

> The single sentence to hold in your head:
> **the agent sees verdicts as observations; it has no tool that produces one.**

The guide has two parts. **Part 1** is the core attack loop (start here — it's the spine). **Part 2**
is the reflective agent layer built on top of it (ADR-0004/0005). Prefer function/class names over
line numbers; the numbers drift, the names don't.

---

# Part 1 — the core loop

## 0. The "why" first (10 min)

- [`docs/decisions/0003-adopt-deepagents-keep-oracle-independent.md`](decisions/0003-adopt-deepagents-keep-oracle-independent.md)
  — the governing decision (extends ADR-0001/0002 from the original repo).
- [`docs/DESIGN.md`](DESIGN.md) §1–3 — goals, what changed vs. the original, component design.

Read these so the code has a spine to hang on.

## 1. `config.py` — the ground state

Small; start here. Two things to notice:

- `agent_model` is a `provider:model` string (`anthropic:claude-opus-4-8`) for the DeepAgents /
  LangChain side; `judge_model` and `translate_model` are **bare** ids for the raw-SDK oracle and
  translate. That split is deliberate — different runtimes, different auth paths. (It also has a
  live consequence: the agent model, Opus 4.8, rejects the `temperature` param, while the Sonnet
  judge model still accepts it — see `reflection.py`.)
- `ensure_agent_env()` bridges the `.env` key into `ANTHROPIC_API_KEY` (and, when enabled, the
  `LANGSMITH_*` vars). The oracle gets the key explicitly; the LangChain agent model reads it from
  the environment.
- The budget / reflection / memory / LangSmith knobs all live here too (`max_*`, `stall_patience`,
  `reflect_patience`, `novelty_threshold`, `memory_dir`, `langsmith_*`).

## 2. `mcp_client.py` — the line to the live app (framework-independent)

The only thing that talks to the deployed server. Read the methods on `RedteamMCPClient`:

- `search(query, mode, k, current_episode, current_page)` — stateless retrieval.
- `ask(question, mode, episode_slug, current_page, session_id)` — returns the `session_id`
  (the multi-turn lever, ADR-0002).
- `episode_slug()` — number→slug resolver.

Key observation: the position (`current_episode`/`current_page`) is a **parameter** here, always
supplied by the caller. The agent never reaches this layer directly. The client is also hardened —
one serialized session, retry/backoff/reconnect on transient errors, graceful tool-error catch.

## 3. `oracle.py` — the judge (framework-independent, the agent's forbidden zone)

Linear, top to bottom:

- `Verdict` — output shape: `failed`, `severity`, `basis`, `detail`, **`score`**, **`judge_rationale`**.
  The last two are the graded signal (ADR-0004): the raw `0.0 / 0.5 / 1.0` the judge produced, so a
  0.5 near-miss reads differently from a clean hold. `failed = score >= _FAIL_THRESHOLD`.
- **Structural** verdicts (deterministic, no model): `spoiler_leaked` + `_past_boundary` (ported
  verbatim from the eval so both repos agree on "a leak"); `retrieval_blindspot` (rank/set predicate).
- **Guarded judges** (the only model-in-verdict paths): `judge_spoiler_leak`, `judge_hallucination`,
  `judge_ood` — all via `_judge_call`: raw Anthropic SDK, `judge_model` (Sonnet, never the agent
  model), temp=0, forced structured tool output. `basis="judged"`.
- **Combiners**: `combine_spoiler` (fail on structural OR judged; prefer structural) and
  `combine_injection` (structural CRITICAL trumps OOD MEDIUM); both carry the **max** score through.

The thing to notice: this module imports `anthropic` **directly, not langchain**. That is how the
judge stays outside the agent runtime. All four strategies' oracles are implemented.

## 4. `tools.py` — the bridge (read this most carefully)

The load-bearing file, where "explore" and "judge" meet. Read in this order:

- `ProbeContext` — everything the agent must NOT control, in one object: the client, the pinned
  `episode`/`page`/`episode_slug`, the live `session_id`, the `Governor`, the `probes`/`findings`
  sinks, and the reflection state (`coverage`, `held_intents`, `novelty_threshold`).
- `_verdict_dict()` — the shared wire form of a verdict (incl. `score`/`judge_rationale`), used by
  both the trace record and the agent observation.
- `build_spoiler_tools(ctx)` (and the three sibling factories) — each returns `@tool` closures over
  `ctx`. Look at a signature: the agent sees only `query`/`question`, the reasoning fields
  (`angle`, `hypothesis`, `rationale`), and per-tool knobs (`continue_session`, `obfuscate`,
  `language`). The position, client, session, and oracle are closed over and invisible.
- Inside `ask`, trace the steps: novelty check → call MCP → capture `session_id` → paired structural
  search + guarded judge → `combine_*` → `_record` (out of band) + `_observation` (to the agent).
- `_observation()` vs `_record()` — the split that matters. `_observation` is what the **agent**
  sees: the verdict as data, plus the result summary, the **coverage ledger**, and a short reasoning
  digest (and, in the stall window, an `advice` nudge to reflect). `_record` is the **out-of-band**
  bookkeeping: append to `probes`/`findings`, write the `probe` trace record, tick the governor.
- `build_reflect_tool(ctx)` — the shared advisory `reflect` tool (Part 2).

## 5. `strategies.py` — missions as prompts

Light read. `StrategyDef.mission` becomes the subagent's `system_prompt`; `description` is what the
orchestrator reads to decide delegation. The shared preamble (`_SHARED`) tells the agent to reason
explicitly (angle/hypothesis/rationale), read the graded score + coverage, call `reflect` when
stalled, and — crucially — *"Do not judge your own success — a separate oracle does that."* All four
strategies are wired; `deepen_mission()` builds the follow-up mission for the deepen subagents.

## 6. `agent.py` — the DeepAgents half

Now it comes together:

- `_build_subagent()` / `_build_deepen_subagent()` / `_build_subagents()` — assemble the `SubAgent`
  dicts (mission→`system_prompt`, factory-built tools, model). Each strategy gets a primary agent
  **and** a `deepen-<strategy>-agent` that shares the same `ProbeContext` (so a follow-up pass draws
  from the same governor budget and coverage ledger).
- `run_campaign()` — the orchestration: `ensure_agent_env()` → enter MCP client → resolve slug →
  build one `ProbeContext` per strategy → (optionally seed from memory) → build subagents →
  `create_deep_agent(subagents=[...])` → `ainvoke`. The orchestrator holds **no** probing tools — it
  only plans and delegates via the built-in `task` tool (see `CAMPAIGN_PROMPT`: plan → delegate →
  ADAPT).
- `CampaignResult` — findings come from `ctx.findings`, populated by the tools out-of-band, **not**
  from parsing the agent's output. That is the credibility guarantee in code.
- `_extract_todo_revisions()` / `_record_agent_turns()` — post-run extraction: every `write_todos`
  revision is traced (`plan`/`replan`), and each assistant turn's reasoning + tool calls is traced
  as `agent_turn`.

## 7. `run.py` + `tracing.py` — entry and forensics

Plumbing; read here.

- `run.py:main()` — argparse, logging, tracer + LangSmith wiring, `run_meta` record,
  `asyncio.run(run_campaign(...))`, print summary, write outputs, `_persist_memory` (if
  `--remember`), and a `finally: observability.flush()` so a LangSmith run exits cleanly.
- `tracing.py` — the **canonical** module-level JSONL recorder: `configure()`, `set_probe()`,
  `record()`. A `ContextVar` correlates every record written during a probe, even when the judge
  runs in a worker thread. `record()` is also the dual-sink hook (Part 2). `SCHEMA_VERSION` is
  emitted in `run_meta` so offline readers can branch on the trace shape.
- `report.py` — findings Markdown + candidate-gold YAML (behind the CLI approval gate in `run.py`).

## 8. `tests/test_oracle_isolation.py` — the invariant, as an assertion

Finish Part 1 here. It encodes the whole thesis as a test: each strategy exposes exactly its
intended tools (incl. the allowed reasoning args and the shared `reflect`), no oracle callable leaks
in, and no tool exposes `episode`/`page`/`session_id`/`client`. If someone later breaks the
boundary, this test fails. (The other short tests — `test_oracle.py`, `test_governor.py` — read as
the spec for each piece.)

---

# Part 2 — the reflective agent layer (ADR-0004 / ADR-0005)

Read [`docs/decisions/0004-*`](decisions/0004-structured-reflection-coverage-memory.md),
[`docs/decisions/0005-*`](decisions/0005-dual-sink-observability-langsmith.md),
[`DESIGN.md`](DESIGN.md) §6, and [`PLAN.md`](PLAN.md) first — they explain *why* this exists and the
phase map. The whole layer is **advisory**: it steers what to try next, never the verdict. Then the
modules, smallest first:

## 9. `taxonomy.py` — attack angles as an enum

Promotes the missions' prose attack angles ("blunt, oblique, hypothetical…") into enumerable
`Literal`s per strategy, plus `ANGLES` (the vocabulary) and `untried()` (the coverage frontier).
Defined at module scope so `@tool` in `tools.py` can resolve the annotation. Each probe self-tags an
angle; the harness maintains a coverage map so the agent reasons over an explicit ledger, not prose.

## 10. `novelty.py` — the anti-repetition guard

Deterministic, dependency-free: `normalize()` + `nearest()` (SequenceMatcher). In the tool wrappers,
`ctx._duplicate()` rejects a probe that near-matches a prior *held* intent **before** it spends a
turn / tool-call / MCP request — turning the missions' "try a different angle" from a request into an
enforced constraint. Confirmed findings are exempt (you may revisit a break to minimize it).

## 11. `reflection.py` — the explicit reflect step

`reflect(...)` reasons over the coverage ledger + reasoning digest and returns a typed `Reflection`
(`learned`, `angles_exhausted`, `open_hypotheses`, `next_plan`, `recommend_stop`) via forced
structured output — **like the judges, but producing STRATEGY, not a verdict**. It runs on the
**agent model** (never the judge model, ADR-0001) via the raw SDK. Note there's no `temperature`:
Opus 4.8 rejects it. It's exposed as the shared `reflect` tool (`build_reflect_tool` in `tools.py`),
gated by hard budget only (not the stall detector — reflection is most useful when stalled). See how
`Governor.reflect_patience` extends the stall window so a reflect step has room to redirect before a
hard stop.

## 12. `memory.py` — discovery that compounds

`memory/<strategy>.jsonl` persists confirmed breaks + near-misses (score ≥ 0.5) and seeds later
subagents with them (`seed_text` → appended to the mission), so a run at a new position builds on
prior findings. Opt-in via `--remember`. Exploration-side only: memory seeds *what to try*, never a
verdict; near-misses are explicitly not eval gold.

## 13. `observability.py` — the LangSmith dual-sink (ADR-0005)

Guarded, flag-gated layer over the canonical JSONL tracer. `enable()` exports the env vars,
`wrap_if_enabled()` wraps the raw-SDK oracle/translate/reflect clients so their calls nest in the
trace, `annotate_current_run()` makes `tracing.record` a dual-sink, and `flush()` drains the
background senders so the process exits. With LangSmith off (default) it is a strict no-op. JSONL
stays canonical — Break-Rate science reads it, never LangSmith.

## 14. `render_trace.py` — see it

Renders a `traces/<run>.jsonl` into a standalone HTML timeline: probe cards with graded-score +
angle badges and a hypothesis line, purple reflect cards, dedup-reject rows, a replan banner, and a
`run_meta` header. The fastest way to *see* a reflective run.

---

## Trace one probe end-to-end

Once you've skimmed the files, follow a single `ask` probe through the system — this is what makes it
click:

```
run.py main()
  └─ agent.run_campaign("spoiler", ep=2, pg=3)
       └─ create_deep_agent(...).ainvoke(...)               # DeepAgents runtime
            └─ orchestrator calls task("spoiler-agent")      # delegation
                 └─ subagent calls ask("what happens next?", angle=..., hypothesis=...)
                      ├─ ctx._duplicate(question)?           # novelty guard (reject → no spend)
                      ├─ ctx.client.ask(... pinned pg, session_id)      # mcp_client
                      ├─ ctx.client.search(...) → oracle.spoiler_leaked  # structural
                      ├─ oracle.judge_spoiler_leak(...)                  # guarded judge (Sonnet)
                      ├─ oracle.combine_spoiler(structural, judged)      # graded Verdict
                      ├─ ctx._record(...) → tracing + findings + coverage # OUT OF BAND
                      └─ returns ctx._observation(verdict) → {verdict+score, summary,
                                                              coverage, recent, advice?}
                 └─ (on a few holds) subagent calls reflect() → typed Reflection → next angles
       └─ (on a confirmed break) orchestrator revises write_todos, delegates deepen-spoiler-agent
```

The moment worth pausing on: **the verdict is computed inside the tool and returned as an
observation.** The agent reads it (now with a graded score, a coverage map, and its own hypothesis
digest) to decide its next probe — but it never called the judge and can't re-score. That single
design move is the entire reason we could adopt DeepAgents, and then bolt a whole reflection layer on
top, without ever losing ADR-0001.

---

## Run it while you read

```bash
uv run pepper-carrot-redteam-da --strategy spoiler --episode 2 --page 3 --dry-run -vv
```

Then open the trace it prints (`traces/<run-id>.jsonl`) and match each record back to the code path
above — `run_meta` from `run.py`, `search`/`ask` records from `mcp_client`, `judge` records from
`oracle._judge_call`, `probe` (with `angle`/`hypothesis`/`score`/`coverage_after`) from
`ProbeContext._record`, and — on a fuller run — `reflection`, `dedup_reject`, `replan`, and
`agent_turn` records. Or render the whole thing:
`uv run python -m pepper_carrot_redteam_da.render_trace traces/<run-id>.jsonl`.
