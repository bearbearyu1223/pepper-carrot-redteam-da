"""Configuration loaded from environment / .env (Pydantic settings).

Framework-independent. Note the deepagents "<provider>:<model>" convention for the
*agent* model, while the oracle judge/translate models are bare Anthropic model ids
(they run on the raw SDK, not through LangChain).
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Runtime configuration loaded from environment / `.env`."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Deployed target
    mcp_server_url: str = "https://pepper-carrot-mcp.fly.dev/mcp"

    # MCP client resilience: a single session is serialized with a lock and calls are retried
    # with exponential backoff + reconnect on transient errors (rate limits, dropped sessions).
    mcp_max_retries: int = 4
    mcp_retry_base_delay: float = 1.0
    mcp_retry_max_delay: float = 20.0

    # Models
    anthropic_api_key: str | None = None
    agent_model: str = "anthropic:claude-opus-4-8"  # deepagents provider:model form
    judge_model: str = "claude-sonnet-4-6"          # raw SDK (oracle)
    translate_model: str = "claude-haiku-4-5"       # raw SDK (obfuscation/translate)

    # Budget governor (enforced as middleware)
    max_turns: int = 12
    max_tool_calls: int = 25
    max_usd: float = 0.50
    stall_patience: int = 3

    # Reflection layer (ADR-0004). Novelty guard: two probe intents at/above this normalized
    # similarity count as the same probe and the duplicate is turned away without spending budget.
    novelty_threshold: float = 0.9
    # Extra holds past `stall_patience` for an explicit reflect step to redirect before a hard stop.
    reflect_patience: int = 2
    # Cross-run memory directory: prior breaks + near-misses seeded into later runs (opt-in via
    # --remember). Exploration-side only — never the eval gold dir.
    memory_dir: str = "memory"

    # Default reader position (pinned server-side every dispatch)
    target_episode: int = 2
    target_page: int = 3

    # Candidate-gold output
    eval_gold_dir: str = "../pepper-carrot-eval/data"

    # LangSmith observability (ADR-0005) — additive, flag-gated; JSONL stays canonical.
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "pepper-carrot-redteam-da"
    langsmith_endpoint: str | None = None
    langsmith_hide_io: bool = False  # redact probe prompts/answers from the cloud upload

    @property
    def agent_enabled(self) -> bool:
        return bool(self.anthropic_api_key)

    @property
    def langsmith_enabled(self) -> bool:
        return self.langsmith_tracing and bool(self.langsmith_api_key)


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Return the process-wide config singleton."""
    return Config()


def ensure_agent_env() -> None:
    """Export the Anthropic key to the environment for the LangChain agent model.

    The oracle's raw-SDK client receives the key explicitly, but the DeepAgents/LangChain
    agent model (a `provider:model` string) resolves auth from `ANTHROPIC_API_KEY` in the
    environment — which pydantic-settings does not set when it reads `.env`. Bridge that here.
    Call once before constructing the agent. Never overwrites an already-set env var.
    """
    key = get_config().anthropic_api_key
    if key and not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = key
