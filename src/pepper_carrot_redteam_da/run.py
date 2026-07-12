"""CLI entrypoint — thin wrapper over the DeepAgents campaign orchestrator.

    uv run pepper-carrot-redteam-da --strategy spoiler --episode 2 --page 3 --dry-run

TODO(Phase 2/5): argparse (--strategy, --episode, --page, --max-tool-calls, --dry-run,
--multi-turn, --no-trace, -v/-vv), logging setup, async orchestration into run_campaign.
"""

from __future__ import annotations


def main() -> None:
    """Console-script entrypoint. TODO(Phase 2)."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
