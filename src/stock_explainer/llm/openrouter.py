"""OpenRouter adapter (OpenAI-compatible chat completions), giving access to many models,
including Claude, through one key."""

import json
import re
from typing import Any

import httpx

from stock_explainer.llm.base import (
    AssistantTurn,
    ModelError,
    StopReason,
    ToolCall,
    ToolResult,
    ToolSpec,
)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
APP_TITLE = "Stock Move Explainer"
MAX_OUTPUT_TOKENS = 16000

_STOP_REASONS = {
    "stop": StopReason.END,
    "tool_calls": StopReason.TOOL_USE,
    "length": StopReason.TRUNCATED,
    "content_filter": StopReason.REFUSAL,
}
_SCHEMA_NAME = re.compile(r"[^a-zA-Z0-9_-]")


def _tool_definition(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        },
    }


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}  # the tool handler reports missing arguments back to the model
    return value if isinstance(value, dict) else {}


class OpenRouterConversation:
    def __init__(self, provider: "OpenRouterProvider", messages, tools):
        self._provider = provider
        self._messages: list[dict[str, Any]] = messages
        self._tools = tools

    def step(self) -> AssistantTurn:
        body: dict[str, Any] = {"messages": self._messages}
        if self._tools:
            body["tools"] = self._tools
        choice = self._provider.post(body)["choices"][0]
        message = choice["message"]
        # Replay the assistant message unchanged (it may carry reasoning_details).
        self._messages.append(message)
        finish_reason = choice.get("finish_reason")
        if finish_reason == "error":
            raise ModelError("The model provider returned an error")
        tool_calls = [
            ToolCall(
                call["id"],
                call["function"]["name"],
                _parse_arguments(call["function"].get("arguments")),
            )
            for call in message.get("tool_calls") or []
        ]
        stop = _STOP_REASONS.get(finish_reason, StopReason.END)
        if tool_calls and stop is StopReason.END:
            stop = StopReason.TOOL_USE  # some providers report "stop" alongside tool calls
        return AssistantTurn(stop=stop, text=message.get("content") or "", tool_calls=tool_calls)

    def add_tool_results(self, results: list[ToolResult]) -> None:
        for result in results:
            content = f"ERROR: {result.content}" if result.is_error else result.content
            self._messages.append(
                {"role": "tool", "tool_call_id": result.call_id, "content": content}
            )

    def add_user_message(self, text: str) -> None:
        self._messages.append({"role": "user", "content": text})


class OpenRouterProvider:
    name = "openrouter"
    supports_server_tools = False

    def __init__(
        self,
        api_key: str,
        model: str,
        effort: str = "medium",
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 300.0,
    ):
        self._api_key = api_key
        self.model = model
        self._effort = effort
        self._http = http_client or httpx.Client(timeout=timeout_seconds)

    def start(self, system, messages, tools, server_tools=None) -> OpenRouterConversation:
        if server_tools:
            raise ValueError("OpenRouter does not run provider-side tools")
        history = [{"role": "system", "content": system}] + [
            {"role": role, "content": text} for role, text in messages
        ]
        return OpenRouterConversation(self, history, [_tool_definition(t) for t in tools])

    def post(self, body: dict[str, Any], timeout_seconds: float | None = None) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "reasoning": {"effort": self._effort},
            **body,
        }
        try:
            response = self._http.post(
                OPENROUTER_URL,
                json=payload,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "X-OpenRouter-Title": APP_TITLE,
                },
                **({"timeout": timeout_seconds} if timeout_seconds else {}),
            )
        except httpx.HTTPError as error:
            raise ModelError(f"Could not reach OpenRouter: {error}") from error
        if response.status_code != 200:
            raise ModelError(
                f"OpenRouter returned HTTP {response.status_code}: {_error_message(response)}"
            )
        data = response.json()
        if "error" in data:  # errors can also arrive with a 200
            raise ModelError(f"OpenRouter error: {data['error'].get('message', data['error'])}")
        if not data.get("choices"):
            raise ModelError("OpenRouter returned no choices")
        return data

    def complete_json(self, system, user, schema, timeout_seconds) -> dict[str, Any]:
        data = self.post(
            {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": schema},
                },
                # Route only to providers that honour the response format.
                "provider": {"require_parameters": True},
            },
            timeout_seconds=timeout_seconds,
        )
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ModelError("The model's answer was cut off")
        return _parse_json(choice["message"].get("content"))


def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return response.text[:200]


def _parse_json(text: str | None) -> dict[str, Any]:
    if not text:
        raise ModelError("The model returned no text")
    text = text.strip()
    if text.startswith("```"):  # tolerate a fenced block from models without strict JSON
        text = text.strip("`").removeprefix("json").strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ModelError("The model returned invalid JSON") from error
    if not isinstance(value, dict):
        raise ModelError("The model returned JSON that is not an object")
    return value
