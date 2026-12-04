"""Provider-neutral model interface.

The agent, chat and specialists only see these types. Each provider adapter (OpenRouter,
Anthropic, ...) translates them to its own wire format and keeps the conversation history
in that format, because providers need their own assistant messages replayed unchanged.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol


class ModelError(Exception):
    pass


@dataclass(frozen=True)
class ToolSpec:
    """A client-side tool: we run it when the model calls it."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema object


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


class StopReason(StrEnum):
    END = "end"  # the model finished its turn
    TOOL_USE = "tool_use"  # the model wants tool results
    PAUSED = "paused"  # a provider-run tool needs another step; call step() again
    REFUSAL = "refusal"
    TRUNCATED = "truncated"  # hit the output token limit


@dataclass(frozen=True)
class AssistantTurn:
    stop: StopReason
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Results of provider-run tools (e.g. Anthropic web search): (tool name, raw block).
    server_tool_results: list[tuple[str, Any]] = field(default_factory=list)


class Conversation(Protocol):
    def step(self) -> AssistantTurn: ...

    def add_tool_results(self, results: list[ToolResult]) -> None: ...

    def add_user_message(self, text: str) -> None: ...


@dataclass(frozen=True)
class AccountBalance:
    """A provider account's credit, in dollars."""

    provider: str
    total_credits_usd: float
    total_usage_usd: float
    remaining_usd: float


class ModelProvider(Protocol):
    name: str
    model: str
    supports_server_tools: bool

    def start(
        self,
        system: str,
        messages: list[tuple[str, str]],
        tools: list[ToolSpec],
        server_tools: list[dict[str, Any]] | None = None,
    ) -> Conversation:
        """Opens a conversation. `messages` are (role, text) pairs, roles user/assistant,
        ending with a user message. `server_tools` are provider-run tool definitions and
        are only accepted when `supports_server_tools` is true."""
        ...

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any], timeout_seconds: float
    ) -> dict[str, Any]:
        """One-shot call that returns a JSON object matching `schema`."""
        ...
