"""Configuration loaded from environment / .env (Pydantic settings).

Framework-independent. Note the deepagents "<provider>:<model>" convention for the
*agent* model, while the oracle judge/translate models are bare Anthropic model ids
(they run on the raw SDK, not through LangChain).
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Runtime configuration. TODO(Phase 1): finalize fields + validation."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Deployed target
    mcp_server_url: str = "https://pepper-carrot-mcp.fly.dev/mcp"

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

    # Default reader position (pinned server-side every dispatch)
    target_episode: int = 2
    target_page: int = 3

    # Candidate-gold output
    eval_gold_dir: str = "../pepper-carrot-eval/data"

    @property
    def agent_enabled(self) -> bool:
        return bool(self.anthropic_api_key)


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Return the process-wide config singleton."""
    return Config()
