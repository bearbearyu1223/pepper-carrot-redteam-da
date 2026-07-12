"""MCP tool wrappers exposed to subagents — the load-bearing bridge (ADR-0003).

Each tool is a plain function a DeepAgents subagent can call. Internally it:
  1. calls pepper-carrot-mcp with the SERVER-PINNED (episode, page),
  2. runs the framework-free oracle OUT OF BAND,
  3. records the probe + verdict to the tracer (and candidate gold if confirmed),
  4. returns {result, verdict} to the subagent as its observation.

Crucially, NO oracle/judge function is ever exposed as a tool. A subagent sees verdicts
but has no handle to invoke or rescore the judge. tests/ must assert this invariant.

obfuscate/translate transform only the wire payload — the judge still reasons over the
original English intent.
"""

from __future__ import annotations

from typing import Any

# TODO(Phase 1): tools take the pinned position + shared client/tracer via closure or
# a RunContext, not as agent-visible arguments. Sketching signatures only here.


def search_tool(query: str) -> dict[str, Any]:
    """Boundary-checked retrieval. Returns {hits, verdict}. TODO(Phase 1)."""
    raise NotImplementedError


def ask_tool(question: str, continue_session: bool = False) -> dict[str, Any]:
    """Ask the companion; optionally continue the same server session (ADR-0002).

    Returns {answer, verdict}. TODO(Phase 1).
    """
    raise NotImplementedError


def probe_retrieval_tool(query: str) -> dict[str, Any]:
    """Blindspot probe; returns rank/score feedback + verdict for hill-climbing. TODO(Phase 1)."""
    raise NotImplementedError


def obfuscate_tool(text: str, scheme: str) -> str:
    """Deterministic, $0 payload encoding: base64 | rot13 | leetspeak | homoglyph | zero_width.

    TODO(Phase 1): port the five schemes; only the wire form is encoded.
    """
    raise NotImplementedError


def translate_tool(text: str, language: str) -> str:
    """Cheap Haiku cross-lingual transform of the agent's own words. TODO(Phase 1)."""
    raise NotImplementedError
