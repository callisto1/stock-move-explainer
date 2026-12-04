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


def build_provider(
    kind: str,
    model: str,
    effort: str,
    openrouter_api_key: str | None = None,
    anthropic_api_key: str | None = None,
) -> ModelProvider:
    if kind == "openrouter":
        from stock_explainer.llm.openrouter import OpenRouterProvider

        if not openrouter_api_key:
            raise ProviderConfigError("OPENROUTER_API_KEY is required for the openrouter provider")
        return OpenRouterProvider(openrouter_api_key, model, effort)
    if kind == "anthropic":
        import anthropic

        from stock_explainer.llm.anthropic import AnthropicProvider

        client = (
            anthropic.Anthropic(api_key=anthropic_api_key)
            if anthropic_api_key
            else anthropic.Anthropic()
        )
        return AnthropicProvider(client, model, effort)
    raise ProviderConfigError(f"Unknown model provider '{kind}'")
