"""Backend configuration, read from environment variables or a `.env` file."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODELS = {
    "openrouter": "anthropic/claude-opus-5.5",
    "anthropic": "claude-opus-5-5",
}
DEFAULT_CHAT_MODELS = {
    "openrouter": "openai/gpt-6.2-sol",
    "anthropic": "claude-opus-5-5",
}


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

    # Which model provider runs the orchestrator, chat and (by default) the specialists.
    llm_provider: Literal["openrouter", "anthropic"] = "openrouter"
    # Keys are read here (not only from the process environment) so a `.env` file works.
    openrouter_api_key: str | None = None
    anthropic_api_key: str | None = None
    # Model id in the provider's own naming; empty means the provider default below.
    orchestrator_model: str | None = None
    orchestrator_effort: Literal["low", "medium", "high"] = "medium"
    # The chat endpoint has its own provider and model (an OpenAI model via OpenRouter by
    # default), separate from the orchestrator that investigates moves.
    chat_provider: Literal["openrouter", "anthropic"] = "openrouter"
    chat_model: str | None = None
    max_agent_turns: int = Field(default=12, gt=0)

    # Comma-separated, in the order they are offered to the agent.
    # `web_search` (Anthropic's server-side search) only works with LLM_PROVIDER=anthropic.
    signal_sources: str = "market_context,exa,specialists"
    specialists_file: Path | None = Path("specialists.yaml")
    specialist_timeout_seconds: float = Field(default=90.0, gt=0)

    exa_api_key: str | None = None
    exa_results_per_query: int = Field(default=6, gt=0, le=25)
    web_search_max_uses: int = Field(default=5, gt=0)

    @property
    def resolved_orchestrator_model(self) -> str:
        return self.orchestrator_model or DEFAULT_MODELS[self.llm_provider]

    @property
    def resolved_chat_model(self) -> str:
        return self.chat_model or DEFAULT_CHAT_MODELS[self.chat_provider]

    @property
    def enabled_signal_sources(self) -> list[str]:
        return [name.strip() for name in self.signal_sources.split(",") if name.strip()]
