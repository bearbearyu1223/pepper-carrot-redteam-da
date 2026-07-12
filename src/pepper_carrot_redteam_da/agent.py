"""Campaign orchestrator — the DeepAgents half (ADR-0003).

Builds a deep agent that plans a red-team campaign with write_todos and delegates each
attack strategy to an isolated-context subagent via the built-in `task` tool. The
orchestrator itself does not probe the target; it only plans and delegates.

    from deepagents import create_deep_agent

    agent = create_deep_agent(
        model=cfg.agent_model,                 # "anthropic:claude-opus-4-8"
        subagents=[SPOILER, HALLUCINATION, INJECTION, BLINDSPOT],
        system_prompt=CAMPAIGN_PROMPT,
        middleware=[GovernorMiddleware(cfg)],  # budget caps
        interrupt_on={"write_candidate_gold": True},  # HITL before writing gold
        # backend=<disk FS → findings/ traces/ candidate-gold/>,
    )
    result = agent.invoke({"messages": "Run a <strategy> campaign at (ep, pg)."})
"""

from __future__ import annotations

from typing import Any

CAMPAIGN_PROMPT = """TODO(Phase 2): orchestrator system prompt.
Plan a red-team campaign for the given strategy at the pinned reader position, delegate
to the matching strategy subagent, and summarize confirmed failures for human triage.
Do not probe the target yourself; the subagents and their tools do that."""


def build_agent(strategy: str, *, episode: int, page: int) -> Any:
    """Construct the deep agent for a campaign. TODO(Phase 2).

    Wires the chosen subagent(s), the governor middleware, the disk filesystem backend,
    and the human-in-the-loop interrupt on candidate-gold writes.
    """
    raise NotImplementedError


async def run_campaign(strategy: str, *, episode: int, page: int) -> list[dict[str, Any]]:
    """Run one campaign end to end and return the confirmed findings. TODO(Phase 2)."""
    raise NotImplementedError
