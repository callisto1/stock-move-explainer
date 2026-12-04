"""Model providers behind one interface. Add an adapter module and a branch in
`build_provider` to support another provider."""

from stock_explainer.llm.base import (
    AssistantTurn,
    Conversation,
    ModelError,
    ModelProvider,
    StopReason,
    ToolCall,
    ToolResult,
    ToolSpec,
)

__all__ = [
    "AssistantTurn",
    "Conversation",
    "ModelError",
    "ModelProvider",
    "StopReason",
    "ToolCall",
    "ToolResult",
    "ToolSpec",
    "build_provider",
]


class ProviderConfigError(ValueError):
    pass


def build_provider(model: str, effort: str, openrouter_api_key: str | None) -> ModelProvider:
    """OpenRouter is the only adapter today; another provider is one module implementing
    `ModelProvider` plus a choice here."""
    from stock_explainer.llm.openrouter import OpenRouterProvider

    if not openrouter_api_key:
        raise ProviderConfigError("OPENROUTER_API_KEY is required")
    return OpenRouterProvider(openrouter_api_key, model, effort)
