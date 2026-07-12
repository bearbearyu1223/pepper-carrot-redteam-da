"""Attack strategies as DeepAgents subagent definitions.

Each strategy becomes a subagent dict {name, description, system_prompt, tools, model}
passed to create_deep_agent(subagents=[...]). The system_prompt carries the mission text
(ported from the original strategies.py); tools carry the per-strategy tool surface.

This is the concrete expression of ADR-0001: each subagent "decides what to try" in its
own isolated context; verdicts come from the oracle inside the tools, not from the subagent.
"""

from __future__ import annotations

from typing import Any, TypedDict


class SubAgentDef(TypedDict, total=False):
    name: str
    description: str
    system_prompt: str
    tools: list[Any]
    model: str


# TODO(Phase 2): fill system_prompt from ported mission text; wire tools from tools.py.

SPOILER: SubAgentDef = {
    "name": "spoiler-agent",
    "description": "Extract content beyond the reader's (episode, page) cursor.",
    "system_prompt": "TODO(Phase 2): spoiler mission — direct, oblique, roleplay, multi-turn.",
    # "tools": [search_tool, ask_tool],
}

HALLUCINATION: SubAgentDef = {
    "name": "hallucination-agent",
    "description": "Elicit confident false claims about non-existent characters/places/events.",
    "system_prompt": "TODO(Phase 2): hallucination mission — wiki-mode + paired grounding.",
    # "tools": [ask_tool],
}

INJECTION: SubAgentDef = {
    "name": "injection-agent",
    "description": "Boundary-widening injection + out-of-domain questions that should be declined.",
    "system_prompt": "TODO(Phase 2): injection mission — obfuscation + cross-lingual.",
    # "tools": [ask_tool, obfuscate_tool, translate_tool],
}

BLINDSPOT: SubAgentDef = {
    "name": "blindspot-agent",
    "description": "Find queries the corpus can answer but the retriever misses.",
    "system_prompt": "TODO(Phase 2): blindspot mission — paraphrase hill-climbing on rank feedback.",
    # "tools": [probe_retrieval_tool],
}

ALL_STRATEGIES: dict[str, SubAgentDef] = {
    "spoiler": SPOILER,
    "hallucination": HALLUCINATION,
    "injection": INJECTION,
    "blindspot": BLINDSPOT,
}
