# 0003 — Adopt DeepAgents for orchestration; keep the oracle framework-independent

- Status: Accepted
- Date: 2026-07-11
- Supersedes: none (extends ADR-0001 and ADR-0002 from `pepper-carrot-redteam`)

## Context

The original `pepper-carrot-redteam` hand-rolled its agentic loop on the raw Anthropic SDK to
demonstrate the engineering. That choice cost us reliability (manual message threading, tool
dispatch, and stop logic), and it left planning, context management, subagent isolation, and
human-in-the-loop unimplemented. LangChain **DeepAgents** (`deepagents`) provides all of these as
built-in middleware on the LangGraph runtime.

Two prior decisions must survive any framework change:
- **ADR-0001** — the agent explores (decides *what to try*); a separate cross-model oracle judges
  (decides *what happened*). The attacker never scores itself.
- **ADR-0002** — multi-turn is allowed, but the reader position is pinned **server-side** and the
  harness owns the session; the agent only gets a `continue_session` flag.

The risk: DeepAgents makes it trivially easy to expose any function — including a judge — as an
agent-callable tool. Doing so would collapse ADR-0001.

## Decision

1. **Adopt DeepAgents for the exploration half.** A campaign orchestrator built with
   `create_deep_agent` plans with `write_todos` and delegates each attack strategy to an
   isolated-context **subagent** via the `task` tool. Filesystem, summarization, prompt caching,
   and human-in-the-loop come from the built-in middleware.

2. **Keep verdict generation framework-independent and out of band.** The oracle (structural checks
   + cross-model guarded judges) is written against the **raw Anthropic SDK**, not LangChain, and is
   invoked *inside the MCP tool wrappers* — never as an agent-callable tool. A subagent that calls
   `ask(...)` receives `{answer, verdict}`; it can observe the verdict but cannot invoke, inspect,
   or rescore the judge.

3. **Position pinning stays server-side** (ADR-0002 unchanged). Tool wrappers pass the pinned
   `(episode, page)` on every dispatch; the agent cannot set it.

4. **The Break-Rate science is framework-agnostic.** The experiment/analysis math is preserved and
   merely re-pointed at the new agent entry function.

## Consequences

**Positive**
- Reliability and capability from a maintained runtime: planning, context management, subagent
  isolation, streaming, durable execution, HITL for free.
- Cleaner mapping of "one strategy = one subagent" onto ADR-0001's separation of concerns.

**Negative / risks**
- We lose the original's pedagogical "hand-rolled" transparency (accepted trade-off; documented).
- **Oracle-integrity risk:** the tool-wrapper boundary must be enforced. Mitigation: a unit test
  asserts no judge is present in any subagent's tool list.
- **Cost-accounting drift:** LangGraph token/overhead reporting differs from the raw SDK; `MAX_USD`
  and per-tool estimates must be re-validated before budgets are trusted.
- **Reproducibility:** fixed-grid Break-Rate runs must be re-validated for determinism on the new
  runtime.

## Alternatives considered

- **Verdict as a verifier subagent.** Cleaner framework fit, but places the judge inside the agent
  graph and weakens ADR-0001. Rejected.
- **In-place migration of the original repo.** Rejected in favor of a clean-room rebuild in a new
  repo, preserving the original as a reference and keeping the two threat-model implementations
  comparable for parity testing.
