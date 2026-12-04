"""Backend configuration, read from environment variables or a `.env` file."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# OpenRouter model ids. Every model call goes through OpenRouter.
DEFAULT_ORCHESTRATOR_MODEL = "anthropic/claude-opus-5.5"
DEFAULT_CHAT_MODEL = "openai/gpt-6.2-sol"
DEFAULT_WEB_SEARCH_MODEL = "openai/gpt-6.2-sol"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # What counts as a "major" move. Deliberately not an API parameter: the service
    # owns the definition so every client sees the same set of explained moves.
    move_threshold_pct: float = Field(default=2.0, gt=0)
    default_lookback_days: int = Field(default=90, gt=0)
    max_lookback_days: int = Field(default=730, gt=0)
    # Cost guard: at most this many unexplained moves are sent to the agent per request,
    # largest absolute change first.
    max_moves_explained: int = Field(default=10, ge=0)
    # Failed explanations are retried by GET up to this many attempts; after that only
    # POST /refresh tries again, so a persistent failure does not cost money on every request.
    max_explain_attempts: int = Field(default=3, gt=0)
    # Moves explained in parallel. Lower it if the model provider rate-limits you.
    explain_concurrency: int = Field(default=3, gt=0, le=16)

    database_path: Path = Path("data/stock_explainer.db")

    # Keys are read here (not only from the process environment) so a `.env` file works.
    openrouter_api_key: str | None = None
    # The model that investigates moves (and, by default, the specialists).
    orchestrator_model: str = DEFAULT_ORCHESTRATOR_MODEL
    orchestrator_effort: Literal["low", "medium", "high"] = "medium"
    # Chat has its own model, separate from the orchestrator.
    chat_model: str = DEFAULT_CHAT_MODEL
    max_agent_turns: int = Field(default=12, gt=0)

    # Comma-separated, in the order they are offered to the agent.
    signal_sources: str = "market_context,exa,web_search,specialists"
    specialists_file: Path | None = Path("specialists.yaml")
    specialist_timeout_seconds: float = Field(default=90.0, gt=0)

    exa_api_key: str | None = None
    exa_results_per_query: int = Field(default=6, gt=0, le=25)
    # OpenRouter web search: the (small) model that runs each search, and results per search.
    web_search_model: str = DEFAULT_WEB_SEARCH_MODEL
    web_search_max_results: int = Field(default=5, gt=0, le=25)

    @property
    def enabled_signal_sources(self) -> list[str]:
        return [name.strip() for name in self.signal_sources.split(",") if name.strip()]
