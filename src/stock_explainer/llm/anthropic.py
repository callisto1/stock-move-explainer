"""Anthropic Messages API adapter."""

import json
from typing import Any

from stock_explainer.llm.base import (
    AssistantTurn,
    ModelError,
    StopReason,
    ToolCall,
    ToolResult,
    ToolSpec,
)

# Server-side refusal fallback: if the model declines, the API retries on a fallback model
# inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_OUTPUT_TOKENS = 16000

_STOP_REASONS = {
    "end_turn": StopReason.END,
    "stop_sequence": StopReason.END,
    "tool_use": StopReason.TOOL_USE,
    "pause_turn": StopReason.PAUSED,
    "refusal": StopReason.REFUSAL,
    "max_tokens": StopReason.TRUNCATED,
}


def _tool_definition(spec: ToolSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "input_schema": spec.parameters,
        "strict": True,
    }


class AnthropicConversation:
    def __init__(self, provider: "AnthropicProvider", system: str, messages, tools):
        self._provider = provider
        self._system = system
        self._messages: list[dict[str, Any]] = messages
        self._tools = tools

    def step(self) -> AssistantTurn:
        response = self._provider.create(
            system=self._system, messages=self._messages, tools=self._tools
        )
        self._messages.append({"role": "assistant", "content": response.content})
        return AssistantTurn(
            stop=_STOP_REASONS.get(response.stop_reason, StopReason.END),
            text="".join(b.text for b in response.content if b.type == "text"),
            tool_calls=[
                ToolCall(b.id, b.name, dict(b.input))
                for b in response.content
                if b.type == "tool_use"
            ],
            server_tool_results=[
                (b.type.removesuffix("_tool_result"), b)
                for b in response.content
                if b.type.endswith("_tool_result") and b.type != "tool_result"
            ],
        )

    def add_tool_results(self, results: list[ToolResult]) -> None:
        self._messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call_id,
                        "content": r.content,
                        **({"is_error": True} if r.is_error else {}),
                    }
                    for r in results
                ],
            }
        )

    def add_user_message(self, text: str) -> None:
        self._messages.append({"role": "user", "content": text})


class AnthropicProvider:
    name = "anthropic"
    supports_server_tools = True

    def __init__(self, client: Any, model: str, effort: str = "medium"):
        self._client = client
        self.model = model
        self._effort = effort

    def start(self, system, messages, tools, server_tools=None) -> AnthropicConversation:
        definitions = [_tool_definition(t) for t in tools] + list(server_tools or [])
        history = [{"role": role, "content": text} for role, text in messages]
        return AnthropicConversation(self, system, history, definitions)

    def create(self, timeout_seconds: float | None = None, **kwargs: Any) -> Any:
        client = self._client
        if timeout_seconds is not None:
            client = client.with_options(timeout=timeout_seconds)
        output_config = {"effort": self._effort, **kwargs.pop("output_config", {})}
        return client.beta.messages.create(
            model=self.model,
            max_tokens=MAX_OUTPUT_TOKENS,
            output_config=output_config,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            **kwargs,
        )

    def complete_json(self, system, user, schema, timeout_seconds) -> dict[str, Any]:
        response = self.create(
            timeout_seconds=timeout_seconds,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        if response.stop_reason == "refusal":
            raise ModelError("The model declined to answer")
        if response.stop_reason == "max_tokens":
            raise ModelError("The model's answer was cut off")
        text = next((b.text for b in response.content if b.type == "text"), None)
        return _parse_json(text)


def _parse_json(text: str | None) -> dict[str, Any]:
    if not text:
        raise ModelError("The model returned no text")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ModelError("The model returned invalid JSON") from error
    if not isinstance(value, dict):
        raise ModelError("The model returned JSON that is not an object")
    return value
