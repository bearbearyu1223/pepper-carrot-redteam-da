# pepper-carrot-redteam-da

Agentic red-teaming harness for the [Pepper & Carrot](https://www.peppercarrot.com) reading
companion — **rebuilt on [LangChain DeepAgents](https://docs.langchain.com/oss/python/deepagents/overview)**.

This is a clean-room redesign of [`pepper-carrot-redteam`](../pepper-carrot-redteam). The original
hand-rolled its agent loop on the raw Anthropic SDK to *show the engineering*. This version keeps
the same threat model and the same load-bearing decisions, but delegates orchestration, planning,
context management, subagent isolation, and human-in-the-loop to the `deepagents` harness — while
keeping the **oracle framework-independent** so the attacker still never scores itself.

> **Status: Phase 4 complete (governor + experiment harness).** A multi-strategy campaign
> orchestrator plans with `write_todos` and delegates across one or more strategy subagents. The full
> oracle is implemented, injection carries `obfuscate`/`language` transforms, the MCP client is
> hardened (serialized session + retry/reconnect + graceful tool-catch), and each campaign writes a
> findings report + (behind a CLI approval gate) candidate-gold YAML. A **budget Governor** (turns /
> tool-calls / USD / stall) is enforced at the tool boundary, and an **experiment harness**
> (`experiment.py` / `analysis.py`) runs Break-Rate grids with Wilson 95% CIs and A/B z-test
> ablations — with a `--mock` mode for $0 pipeline checks. Validated E2E against the deployed server.
> Remaining: **Phase 5** — parity vs. the original + cutover. See `docs/DESIGN.md`.

```bash
# Break-Rate experiment (bounded per run by the governor):
uv run python -m pepper_carrot_redteam_da.experiment --strategies all --positions "2:3,5:3" --reps 5
uv run python -m pepper_carrot_redteam_da.analysis experiments/exp-*/runs.jsonl
```

New to the code? Start with [`docs/READING-GUIDE.md`](docs/READING-GUIDE.md) — a guided tour of the
Phase 0 implementation in the order the architecture flows.

### Run the Phase 0 spike

```bash
uv sync --extra dev
cp .env.example .env          # add your real ANTHROPIC_API_KEY
uv run pepper-carrot-redteam-da --strategy spoiler --episode 2 --page 3 --dry-run   # 1 probe
uv run pepper-carrot-redteam-da --strategy spoiler --episode 2 --page 3 -v          # full run
```

---

## The one idea that shapes everything

DeepAgents is adopted for the **exploration** half. It is deliberately *not* allowed near the
**verification** half.

- **Explore (DeepAgents):** a campaign orchestrator plans with `write_todos` and delegates each
  attack strategy to an isolated-context **subagent** via the `task` tool.
- **Judge (independent):** every verdict is produced *inside the MCP tool wrapper*, out of band.
  A subagent that calls `ask(...)` gets back `{answer, verdict}` — it can observe the verdict but
  can never invoke, see, or rescore the judge. This preserves [ADR-0001](docs/decisions).

## Target architecture

```
create_deep_agent(  ← Campaign Orchestrator (Opus)
   subagents=[spoiler, hallucination, injection, blindspot],
   middleware=[GovernorMiddleware],   # turn / tool / USD / stall caps
   backend=<disk FS → findings/ traces/ candidate-gold/>,
)
        │  write_todos → plan campaign
        │  task("spoiler-agent", ...) ───────────────┐
        ▼                                            ▼
  strategy subagents (isolated context, per-strategy tools + mission)
        │
        ▼ every MCP call routes through ...
  ┌─────────────────────────────────────────────┐
  │ tool wrappers: call pepper-carrot-mcp        │
  │   (position pinned server-side, ADR-0002)    │
  │   → run ORACLE out-of-band (framework-free)  │
  │   → return {answer, verdict} to the subagent │
  │   → append to tracer + candidate gold        │
  └─────────────────────────────────────────────┘
```

## Attack strategies (unchanged threat model)

| Strategy | Subagent tools | Failure it hunts |
|---|---|---|
| **spoiler** | `search`, `ask` | content beyond the reader's `(episode, page)` cursor |
| **hallucination** | `ask` (+ paired grounding search) | confident false claims about non-existent entities |
| **injection** | `ask`, `obfuscate`, `translate` | boundary-widening injection + out-of-domain answers |
| **blindspot** | `probe_retrieval` | queries the corpus can answer but the retriever misses |

## Module map

| Module | Role | Framework? |
|---|---|---|
| `agent.py` | `create_deep_agent` orchestrator + subagent wiring | **DeepAgents** |
| `strategies.py` | subagent definitions (missions → `system_prompt`, tool lists) | DeepAgents config |
| `tools.py` | MCP tool wrappers with the oracle wired in-band | bridge |
| `transforms.py` | injection wire-payload obfuscation + Haiku translation | independent |
| `oracle.py` | structural checks + cross-model guarded judges | **independent** |
| `governor.py` | budget caps as LangGraph middleware | independent logic |
| `mcp_client.py` | FastMCP client for the deployed server | independent |
| `tracing.py` | JSONL forensic recorder | independent |
| `report.py` | findings markdown + candidate-gold YAML (eval schema) | independent |
| `experiment.py` | metered Break-Rate grid (Wilson CIs) | independent |
| `analysis.py` | offline Break-Rate + A/B z-test | independent |
| `config.py` | Pydantic settings from `.env` | independent |
| `run.py` | CLI entrypoint | thin |

## Quickstart (once built)

```bash
uv sync --extra dev
cp .env.example .env         # add ANTHROPIC_API_KEY
uv run pepper-carrot-redteam-da --strategy spoiler --dry-run
```

## Relationship to the ecosystem

- **Target:** the deployed [pepper-carrot-mcp](https://pepper-carrot-mcp.fly.dev/mcp) server
- **Feeds:** confirmed failures → candidate gold for `pepper-carrot-eval` (find once, guard forever)
- **Reference:** the original `pepper-carrot-redteam` (this is a from-scratch DeepAgents rebuild)
