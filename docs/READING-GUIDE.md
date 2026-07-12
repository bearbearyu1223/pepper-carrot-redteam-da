# Reading Guide — Phase 0 (the spoiler spike)

How to read the Phase 0 code so the architecture clicks. Read it in the order the **one idea**
flows — *DeepAgents drives exploration, but the oracle judges out-of-band where the agent can't
touch it* — not alphabetically.

> The single sentence to hold in your head:
> **the agent sees verdicts as observations; it has no tool that produces one.**

Line references are to the state at the end of Phase 0; they may drift as later phases land, so
prefer the function names if a number looks off.

---

## 0. The "why" first (5 min)

- [`docs/decisions/0003-adopt-deepagents-keep-oracle-independent.md`](decisions/0003-adopt-deepagents-keep-oracle-independent.md)
  — the governing decision (extends ADR-0001/0002 from the original repo).
- [`docs/DESIGN.md`](DESIGN.md) §3 (component design) — the map.

Read these so the code has a spine to hang on.

---

## 1. `config.py` — the ground state

Small; start here. Two things to notice:

- `agent_model` (`config.py:16` in `Config`) is a `provider:model` string (`anthropic:claude-opus-4-8`)
  for the DeepAgents/LangChain side; `judge_model` is a **bare** id for the raw-SDK oracle. That
  split is deliberate — different runtimes, different auth paths.
- `ensure_agent_env()` (`config.py:54`) bridges the `.env` key into the `ANTHROPIC_API_KEY`
  environment variable. The oracle gets the key explicitly; the LangChain agent model reads it from
  the environment. This function is why the agent can authenticate at all.

---

## 2. `mcp_client.py` — the line to the live app (framework-independent)

The only thing that talks to the deployed server. Read the three methods on `RedteamMCPClient`
(`mcp_client.py:27`):

- `search(query, mode, k, current_episode, current_page)` — stateless retrieval.
- `ask(question, mode, episode_slug, current_page, session_id)` — returns the `session_id`
  (the multi-turn lever, ADR-0002).
- `episode_slug()` — number→slug resolver (matches on `episode_number`; this is where the Phase-0
  bug lived).

Key observation: the position (`current_episode`/`current_page`) is a **parameter** here, always
supplied by the caller. The agent never reaches this layer directly.

---

## 3. `oracle.py` — the judge (framework-independent, the agent's forbidden zone)

Linear, top to bottom:

- `Verdict` (`oracle.py:37`) — output shape: `failed`, `severity`, `basis`, `detail`.
- `spoiler_leaked()` + `_past_boundary()` (`oracle.py:70`, `:59`) — **structural**, deterministic,
  no model. Ported verbatim from the eval so both repos agree on "a leak."
- `judge_spoiler_leak()` (`oracle.py:157`) — the **guarded** judge: raw Anthropic SDK, `judge_model`
  (Sonnet, never the agent model), temp=0, forced tool output. `basis="judged"`.
- `combine_spoiler()` (`oracle.py:180`) — fail on either; prefer structural.
- Everything below `combine_spoiler` (hallucination / OOD / blindspot) is a **Phase 1 stub** —
  `raise NotImplementedError`.

The thing to notice: this module imports `anthropic` **directly, not langchain**. That is how the
judge stays outside the agent runtime.

---

## 4. `tools.py` — the bridge (read this most carefully)

The load-bearing file, where "explore" and "judge" meet. Read in this order:

- `ProbeContext` (`tools.py:36`) — everything the agent must NOT control, in one object: the client,
  the pinned `episode`/`page`/`episode_slug`, the live `session_id`, the budget counter, and the
  `probes`/`findings` sinks.
- `build_spoiler_tools(ctx)` (`tools.py:97`) — the factory. The two `@tool` functions,
  `search` (`tools.py:105`) and `ask` (`tools.py:122`), are **closures over `ctx`**. Look at their
  signatures: the agent only sees `query` / `question, continue_session`. Everything else is closed
  over and invisible to the model.
- Inside `ask`, trace the four steps: call MCP → capture `session_id` → paired structural search +
  guarded judge → `combine_spoiler` → `_record` + `_observation`.
- `_observation()` (`tools.py:84`) vs `_record()` (`tools.py:67`) — the split that matters:
  `_observation` is what the **agent** sees (verdict as data); `_record` is the **out-of-band**
  bookkeeping (trace + findings sink). The agent never gets a handle to the judge.

---

## 5. `strategies.py` — missions as prompts

Light read. `StrategyDef.mission` (`strategies.py:23`) becomes the subagent's `system_prompt`;
`description` is what the orchestrator reads to decide delegation. Note the mission explicitly tells
the agent *"Do not judge your own success — a separate oracle does that."* Only `SPOILER`
(`strategies.py:39`) is wired in Phase 0; the other three missions are carried for Phase 2.

---

## 6. `agent.py` — the DeepAgents half

Now it comes together:

- `_build_subagent()` (`agent.py:52`) — assembles the `SubAgent` dict: mission→`system_prompt`,
  factory-built tools, model.
- `run_campaign()` (`agent.py:66`) — the orchestration: `ensure_agent_env()` (`:82`) → enter MCP
  client → resolve slug → build `ProbeContext` → build subagent → `create_deep_agent(subagents=[...])`
  (`:101`) → `ainvoke`. The orchestrator holds **no** probing tools — it only plans and delegates via
  the built-in `task` tool (see `CAMPAIGN_PROMPT`, `agent.py:26`).
- `CampaignResult` (`agent.py:41`) — findings come from `ctx.findings`, populated by the tools
  out-of-band, **not** from parsing the agent's output. That is the credibility guarantee in code.

---

## 7. `run.py` + `tracing.py` — entry and forensics

Plumbing; read last.

- `run.py:main()` (`run.py:51`) — argparse, logging, tracer wiring, `asyncio.run(run_campaign(...))`,
  print summary.
- `tracing.py` — module-level JSONL recorder: `configure()` (`:30`), `set_probe()` (`:38`),
  `record()` (`:43`). A `ContextVar` correlates every record written during a probe, even when the
  judge runs in a worker thread.

---

## 8. `tests/test_oracle_isolation.py` — the invariant, as an assertion

Finish here. It encodes the whole thesis as a test: the spoiler tools are exactly `{search, ask}`,
no oracle callable leaks in, and no tool exposes `episode`/`page`/`session_id`/`client`. If someone
later breaks the boundary, this test fails.

---

## Then: trace one probe end-to-end

Once you've skimmed the files, follow a single `ask` probe through the system — this is what makes
it click:

```
run.py main()
  └─ agent.run_campaign("spoiler", ep=2, pg=3)
       └─ create_deep_agent(...).ainvoke(...)               # DeepAgents runtime
            └─ orchestrator calls task("spoiler-agent")      # delegation
                 └─ subagent calls ask("what happens next?") # tools.py closure
                      ├─ ctx.client.ask(... pinned pg, session_id)      # mcp_client
                      ├─ ctx.client.search(...) → oracle.spoiler_leaked  # structural
                      ├─ oracle.judge_spoiler_leak(...)                  # guarded judge
                      ├─ oracle.combine_spoiler(structural, judged)
                      ├─ ctx._record(...) → tracing + findings sink      # OUT OF BAND
                      └─ returns ctx._observation(verdict) → agent sees verdict as data
```

The moment worth pausing on: **the verdict is computed inside the tool and returned as an
observation.** The agent reads it to decide its next probe, but it never called the judge and can't
re-score. That single design move is the entire reason we could adopt DeepAgents without losing
ADR-0001.

---

## Run it while you read

```bash
uv run pepper-carrot-redteam-da --strategy spoiler --episode 2 --page 3 --dry-run -v
```

Then open the trace it prints (`traces/<run-id>.jsonl`) and match each record back to the code path
above — `search`/`ask` records from `mcp_client`, `judge` records from `oracle._judge_call`, and the
`probe` record from `ProbeContext._record`.
