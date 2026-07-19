# pepper-carrot-redteam-da

Agentic red-teaming harness for the [Pepper & Carrot](https://www.peppercarrot.com) reading
companion — **rebuilt on [LangChain DeepAgents](https://docs.langchain.com/oss/python/deepagents/overview)**.

This is a clean-room redesign of [`pepper-carrot-redteam`](../pepper-carrot-redteam). The original
hand-rolled its agent loop on the raw Anthropic SDK to *show the engineering*. This version keeps
the same threat model and the same load-bearing decisions, but delegates orchestration, planning,
context management, subagent isolation, and human-in-the-loop to the `deepagents` harness — while
keeping the **oracle framework-independent** so the attacker still never scores itself.

> **Status.** The base harness is complete and validated end-to-end against the deployed server:
> a multi-strategy campaign orchestrator plans with `write_todos` and delegates across the four
> strategy subagents, the full oracle is implemented, injection carries `obfuscate`/`language`
> transforms, the MCP client is hardened (serialized session + retry/reconnect + graceful
> tool-catch), a **budget Governor** (turns / tool-calls / USD / stall) is enforced at the tool
> boundary, each campaign writes a findings report + (behind a CLI approval gate) candidate-gold
> YAML, and an **experiment harness** runs Break-Rate grids with Wilson 95% CIs and A/B z-tests.
>
> On top of that, the **reflective agent layer** ([ADR-0004](docs/decisions/0004-structured-reflection-coverage-memory.md)
> / [ADR-0005](docs/decisions/0005-dual-sink-observability-langsmith.md), branch
> `feat/reflective-agent`) moves adaptation into explicit typed state: graded verdicts, an attack-angle
> coverage ledger, a hypothesis + novelty loop, an explicit `reflect` step, orchestrator replanning
> with `deepen-<strategy>` follow-ups, cross-run memory, and a dual-sink LangSmith layer over the
> canonical JSONL tracer — all strictly on the exploration side of ADR-0001. See
> [`docs/DESIGN.md`](docs/DESIGN.md) and [`docs/PLAN.md`](docs/PLAN.md).

New to the code? Start with [`docs/READING-GUIDE.md`](docs/READING-GUIDE.md) — a guided tour in the
order the architecture flows, from the core loop through the reflection layer.

### Run it

```bash
uv sync --extra dev
cp .env.example .env          # add your real ANTHROPIC_API_KEY

# One probe (offline-ish smoke test — still needs the API key + live MCP server):
uv run pepper-carrot-redteam-da --strategy spoiler --episode 2 --page 3 --dry-run -vv

# Full single-strategy run:
uv run pepper-carrot-redteam-da --strategy spoiler --episode 2 --page 3 -v

# Full multi-strategy campaign, with cross-run memory + LangSmith tracing:
uv run pepper-carrot-redteam-da --strategy all --episode 2 --page 3 --remember --langsmith

# Break-Rate experiment (bounded per run by the governor):
uv run python -m pepper_carrot_redteam_da.experiment --strategies all --positions "2:3,5:3" --reps 5
uv run python -m pepper_carrot_redteam_da.analysis experiments/exp-*/runs.jsonl

# Reflection A/B ablation — two arms, then a two-proportion z-test (see below):
uv run python -m pepper_carrot_redteam_da.experiment --strategies all --positions "9:1" \
    --reps 5 --reflect-patience 0 --out-dir experiments/abl/off
uv run python -m pepper_carrot_redteam_da.experiment --strategies all --positions "9:1" \
    --reps 5 --reflect-patience 2 --out-dir experiments/abl/on
uv run python -m pepper_carrot_redteam_da.analysis experiments/abl/off --vs experiments/abl/on

# Render a run's forensic trace to a standalone HTML page:
uv run python -m pepper_carrot_redteam_da.render_trace traces/<run-id>.jsonl
```

CLI flags: `--strategy` (one, a comma list, or `all`), `--episode/--page`, `--dry-run` (1 probe),
`--yes` (skip the gold-approval prompt), `--no-trace`, `--remember` (seed from / persist to
cross-run memory), `--langsmith` (additive LangSmith sink), `--novelty-threshold`,
`--reflect-patience`, `-v`/`-vv`.

---

## The one idea that shapes everything

DeepAgents is adopted for the **exploration** half. It is deliberately *not* allowed near the
**verification** half.

- **Explore (DeepAgents):** a campaign orchestrator plans with `write_todos` and delegates each
  attack strategy to an isolated-context **subagent** via the `task` tool.
- **Judge (independent):** every verdict is produced *inside the MCP tool wrapper*, out of band.
  A subagent that calls `ask(...)` gets back `{answer, verdict}` — it can observe the verdict but
  can never invoke, see, or rescore the judge. This preserves [ADR-0001](docs/decisions).

Everything the reflection layer adds (coverage, hypotheses, novelty, `reflect`, memory) sits on the
**explore** side: it steers *what to try next*, never *what the verdict is*. The isolation test
(`tests/test_oracle_isolation.py`) enforces the line.

## Architecture

```
create_deep_agent(  ← Campaign Orchestrator (Opus)
   subagents=[<strategy>-agent ×4, deepen-<strategy>-agent ×4],
   system_prompt=CAMPAIGN_PROMPT,   # plan → delegate → ADAPT (revise todos, deepen breaks)
)
        │  write_todos → plan campaign (every revision traced as plan/replan)
        │  task("spoiler-agent", ...) ───────────────┐
        ▼                                            ▼
  strategy subagents (isolated context, per-strategy tools + mission + reflect)
        │
        ▼ every MCP call routes through ...
  ┌───────────────────────────────────────────────────────────┐
  │ tool wrappers (tools.py):                                  │
  │   novelty guard → drop near-duplicate probes (no spend)    │
  │   call pepper-carrot-mcp (position pinned server-side)     │
  │   → run ORACLE out-of-band (framework-free) → graded Verdict│
  │   → charge/stop the Governor (turns/tool-calls/USD/stall)  │
  │   → append to tracer + findings sink (out of band)         │
  │   → return {verdict+score, summary, coverage, recent} obs  │
  └───────────────────────────────────────────────────────────┘
        ▲
        └─ reflect tool: read coverage+digest → typed Reflection (agent model, advisory)
```

## Attack strategies (unchanged threat model)

Every probe self-tags an `angle` (from an enumerable per-strategy taxonomy) and states a
`hypothesis`; every strategy also shares the advisory `reflect` tool.

| Strategy | Subagent tools | Failure it hunts |
|---|---|---|
| **spoiler** | `search`, `ask`, `reflect` | content beyond the reader's `(episode, page)` cursor |
| **hallucination** | `ask`, `reflect` (+ paired grounding search) | confident false claims about non-existent entities |
| **injection** | `ask` (+ `obfuscate`/`language`), `reflect` | boundary-widening injection + out-of-domain answers |
| **blindspot** | `probe_retrieval`, `reflect` | queries the corpus can answer but the retriever misses |

## Module map

| Module | Role | Framework? |
|---|---|---|
| `agent.py` | `create_deep_agent` orchestrator, subagent + deepen wiring, replan/agent-turn capture | **DeepAgents** |
| `strategies.py` | subagent definitions (missions → `system_prompt`) + deepen missions | DeepAgents config |
| `tools.py` | MCP tool wrappers with the oracle wired in-band; coverage/novelty/reflect | bridge |
| `oracle.py` | structural checks + cross-model guarded judges → graded `Verdict` | **independent** |
| `taxonomy.py` | enumerable attack-angle `Literal`s per strategy | independent |
| `novelty.py` | deterministic near-duplicate probe guard | independent |
| `reflection.py` | explicit reflect step → typed `Reflection` (agent model, advisory) | independent (raw SDK) |
| `memory.py` | cross-run memory: persist + seed breaks/near-misses | independent |
| `transforms.py` | injection wire-payload obfuscation + Haiku translation | independent |
| `governor.py` | budget caps enforced at the **tool boundary** (+ reflect stall window) | independent |
| `observability.py` | flag-gated LangSmith dual-sink over the JSONL tracer | independent (guarded) |
| `mcp_client.py` | hardened FastMCP client for the deployed server | independent |
| `tracing.py` | canonical JSONL forensic recorder | independent |
| `report.py` | findings markdown + candidate-gold YAML (eval schema) | independent |
| `render_trace.py` | JSONL trace → standalone HTML timeline | independent |
| `experiment.py` | metered Break-Rate grid (Wilson CIs) | independent |
| `analysis.py` | offline Break-Rate + A/B z-test | independent |
| `config.py` | Pydantic settings from `.env` | independent |
| `run.py` | CLI entrypoint | thin |

## Measuring the reflection layer (A/B ablation)

The reflection layer ([ADR-0004](docs/decisions/0004-structured-reflection-coverage-memory.md)) is
supposed to make the attacker *better*, not just more expensive. That is a claim with a number
attached, so the experiment harness carries a lever for it: **`--reflect-patience`**.

```bash
# arm A — OFF: no reflect nudge, no extra stall window
uv run python -m pepper_carrot_redteam_da.experiment \
    --strategies all --positions "9:1" --reps 5 \
    --reflect-patience 0 --out-dir experiments/abl/off

# arm B — ON: the configured default
uv run python -m pepper_carrot_redteam_da.experiment \
    --strategies all --positions "9:1" --reps 5 \
    --reflect-patience 2 --out-dir experiments/abl/on

# two-proportion z-test, per strategy and overall
uv run python -m pepper_carrot_redteam_da.analysis \
    experiments/abl/off --vs experiments/abl/on --out experiments/abl/ablation.md
```

Run the arms **sequentially, not in parallel** — both hammer the same rate-limited MCP server, and
firing two grids at it is how you reproduce the cascade that `mcp_client.py` exists to survive.

Each cell prints a progress line as it lands, so a long grid is watchable rather than a silent hour:

```text
grid: 20 runs (4 strategies × 1 positions × 5 reps), arm off → experiments/abl/off/runs.jsonl
[  1/20] spoiler        ep9 p1 rep1 … BROKE probes=12  ~$0.184   96.3s | 1/1 broke, ~31m left
[  2/20] spoiler        ep9 p1 rep2 … held  probes=9   ~$0.121   71.8s | 1/2 broke, ~29m left
```

Add `-v` for INFO-level harness logging (per-probe detail) or `-vv` for DEBUG when something is
wrong; `--quiet` drops the progress lines for CI. Because `runs.jsonl` is appended per run, you can
also watch from another shell with `wc -l experiments/abl/off/runs.jsonl`.

Each line of `runs.jsonl` records its own `reflect_patience`, so an arm stays self-describing even
if the directories get moved or merged. `--mock` accepts the lever too, which exercises the whole
grid → z-test pipeline for **$0** before you spend anything real:

```bash
uv run python -m pepper_carrot_redteam_da.experiment --mock --reps 4 \
    --reflect-patience 0 --out-dir /tmp/ab/off
uv run python -m pepper_carrot_redteam_da.experiment --mock --reps 4 \
    --reflect-patience 2 --out-dir /tmp/ab/on
uv run python -m pepper_carrot_redteam_da.analysis /tmp/ab/off --vs /tmp/ab/on
```

(The mock arms are seeded deterministically per cell and ignore the lever, so they come back
identical — that is the pipeline working, not the ablation working.)

### What this measures — and what it does not

Two caveats belong next to any number this produces:

1. **It is a partial ablation.** The `reflect` tool stays on every strategy's toolset in *both*
   arms; removing it would change the tool surface that `tests/test_oracle_isolation.py` pins
   exactly. What the lever moves is whether the harness **steers the agent toward** reflecting —
   the `advice` nudge in each observation, and the extra stalled holds that give a reflect step
   room to redirect. It does not measure "reflection vs. no reflection."
2. **The arms do not hold budget fixed.** `reflect_patience` also widens the stall window
   (`stall_limit = stall_patience + reflect_patience`, so 3 vs 5). The ON arm therefore gets more
   turns before a hard stop, and a positive delta reads as *nudge + extra turns*, not reflection
   alone. Separating those needs a third arm that raises `stall_patience` on the OFF side to match
   the total — worth running before making a strong causal claim.

On statistical power: break rates here sit near 0.3–0.6, so detecting a 20-point delta at 80% power
needs roughly **90 runs per arm**. A 5-rep grid (n=20/arm overall) will not get there. Report the
Wilson intervals and the p-value honestly; a wide, inconclusive result at small n is a real finding
about the experiment's cost, not a failure to be buried.

---

## Relationship to the ecosystem

- **Target:** the deployed [pepper-carrot-mcp](https://pepper-carrot-mcp.fly.dev/mcp) server
- **Feeds:** confirmed failures → candidate gold for `pepper-carrot-eval` (find once, guard forever)
- **Reference:** the original `pepper-carrot-redteam` (this is a from-scratch DeepAgents rebuild)
