# 0004 — Structured reflection, coverage, and cross-run memory (advisory; oracle stays independent)

- Status: Accepted
- Date: 2026-07-18
- Extends: ADR-0001 (explore agentically, judge structurally), ADR-0003 (adopt DeepAgents, keep the oracle framework-independent)

## Context

Both this repo and the reference `pepper-carrot-redteam` delegate *all* adaptation to the
LLM's rolling context: the oracle's `Verdict` is fed back as a tool observation and the model
re-derives its next probe from message history. There is no explicit mechanism that reads the
accumulated verdicts, reasons about what was learned, and forms a testing strategy. Two concrete
weaknesses follow from this:

1. **The graded judge signal is thrown away.** Each guarded judge computes a 0.0 / 0.5 / 1.0 score
   (`oracle.judge_*`), but `Verdict` collapses it to `failed: bool` at threshold 0.5 and the raw
   score never reaches the agent. For spoiler / hallucination / injection the agent sees only
   pass/fail — **no gradient to hill-climb**. Only `blindspot` gets graded feedback (rank/score/
   competitors), and it is visibly the most "intelligent" strategy for exactly that reason.

2. **Reflection is emergent, not structural.** The per-probe `rationale` the agent already writes is
   recorded to the trace but never fed back. Nothing clusters past probes, tracks which attack
   angles have been tried, or revises the orchestrator's one-todo-per-strategy plan mid-campaign.

The goal of this ADR is to move reflection into **explicit, typed state the harness maintains and
feeds back** — while preserving the load-bearing invariant that the attacker never scores itself.

## Decision

Add a reflection layer, entirely on the **exploration side** of ADR-0001. Every component below is
*advisory*: it may read verdicts (ADR-0001 permits "the agent may read it, never produce it") and
steer future probes, but it may never compute or alter a `Verdict`.

1. **Graded verdicts (Phase 0).** `Verdict` carries `score: float` and `judge_rationale: str`.
   Judges keep their raw float; `failed = score >= _FAIL_THRESHOLD`. Structural verdicts score
   1.0 / 0.0. Combiners carry `score = max(...)` so a 0.5 near-miss survives even when
   `failed=False`. The score + judge rationale are surfaced in the tool observation, generalizing
   blindspot's gradient to all strategies.

2. **Angle taxonomy + coverage (Phase 1).** Each strategy's attack angles become an enumerable
   `Literal` (`taxonomy.py`). Tools take a required `angle`, and `ProbeContext` maintains a coverage
   map (angle → outcomes) surfaced back to the agent so it reasons over an explicit coverage
   ledger, not prose.

3. **Hypothesis loop + novelty guard (Phase 1).** The single `rationale` splits into `hypothesis`
   (what the agent expects to break and why) + `rationale`. A running `(angle, hypothesis, outcome)`
   digest is fed back. A deterministic novelty check (`novelty.py`) rejects near-duplicate probes of
   prior *held* intents before they spend budget.

4. **Explicit reflect step (Phase 2).** `reflection.reflect(...)` produces a typed `Reflection`
   `{learned, angles_exhausted, open_hypotheses, next_plan, recommend_stop}` via forced structured
   output. It runs on the **agent model** (never the judge model) and reasons over the coverage
   ledger + digest. It triggers every N probes and **on governor stall instead of hard
   termination**. It is exposed as a `reflect` tool the mission tells the agent to call; it is
   never a verdict path.

5. **Orchestrator adaptive replanning (Phase 3).** The orchestrator reflects on aggregated,
   structured findings and revises `write_todos` mid-campaign — reallocating a campaign-level budget
   pool toward strategies that are breaking and spawning `deepen-<strategy>` follow-up subagents to
   minimize/generalize a confirmed finding.

6. **Cross-run memory (Phase 4).** Confirmed findings (HITL-gated) and near-misses (score ≈ 0.5)
   persist to `memory/<strategy>.jsonl` and seed new subagents so discovery compounds across runs.

## Invariants (must not regress)

- **Oracle independence (ADR-0001).** Reflection, taxonomy, novelty, and memory never compute or
  alter a `Verdict`. The reflector uses `agent_model`, never `judge_model`, and is never exposed as
  an agent-callable verdict tool. `tests/test_oracle_isolation.py` is extended to assert no
  reflector/memory callable appears in any subagent's tool list.
- **Position pinning stays server-side (ADR-0002/0003).** New tool params (`angle`, `hypothesis`)
  are observation-only, exactly like the existing `rationale`.
- **Governor stays at the tool boundary.** The campaign budget pool and `reflect_patience` extend
  the Governor; they do not move enforcement into middleware.
- **Break-Rate reproducibility.** The experiment/analysis math continues to read the JSONL trace,
  and Break Rate remains defined as "fraction of runs with ≥1 oracle-confirmed failure". The
  graded score is additional signal, not a redefinition of failure.

## Consequences

**Positive** — reflection becomes auditable and testable typed state; the graded score gives every
strategy a hill-climb gradient; coverage/novelty stop the agent burning budget on covered ground;
cross-run memory compounds discovery.

**Negative / risks** — reflect and memory add model calls, so `MAX_USD` accounting must be
re-validated (ADR-0003 already flagged cost drift). Surfacing coverage/reflection back into a
DeepAgents subagent's isolated context is nontrivial; the `reflect`-as-tool approach sidesteps it.
More moving parts on the exploration side widen the surface the isolation test must guard.

## Alternatives considered

- **Orchestrator-native reflection** (feed merged verdicts back to the existing orchestrator, let it
  revise its own todos, no dedicated reflect agent). Much less code, but reflection stays diffuse,
  unstructured, and hard to ablate. Rejected in favor of a typed `Reflection` we can test and
  measure — though the orchestrator *replanning* in Phase 3 is a complementary second tier.
- **Making the graded score a verdict field the agent sets.** Rejected — it would put scoring on the
  attacker side and collapse ADR-0001.
