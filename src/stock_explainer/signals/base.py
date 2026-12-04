"""The extension point: anything that can supply evidence about a move is a SignalSource.

A source can contribute in two ways, and may do both:

* **Pushed**: `collect()` returns evidence before the agent starts. It is always shown to the
  agent. Use this for cheap, always-relevant signals (e.g. how the market moved that day).
* **Searchable**: `tools()` returns tools the agent may call while it investigates. Use this
  for anything query-driven: news search, a document store, a specialist model.

Every piece of evidence ends up as an `EvidenceItem`, so ranking, storage and the API never
need to know which source produced it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from stock_explainer.domain import EvidenceItem, MoveContext
from stock_explainer.llm import ToolSpec

ToolHandler = Callable[[dict[str, Any]], list[EvidenceItem]]
ServerResultParser = Callable[[Any], list[EvidenceItem]]


@dataclass(frozen=True)
class AgentTool:
    """A tool offered to the agent.

    Client-side tools have a `spec` and a `handler` that we run. Provider-run tools (like
    Anthropic's web search) have a `server_definition` instead, only work with providers that
    support them, and use `parse_server_result` to turn their results into evidence.
    """

    spec: ToolSpec | None = None
    handler: ToolHandler | None = None
    server_definition: dict[str, Any] | None = None
    parse_server_result: ServerResultParser | None = None

    @property
    def name(self) -> str:
        if self.spec is not None:
            return self.spec.name
        if self.server_definition is not None:
            return self.server_definition["name"]
        raise ValueError("AgentTool needs a spec or a server_definition")


class SignalSource:
    name: str = "unnamed"

    def collect(self, context: MoveContext) -> list[EvidenceItem]:
        return []

    def tools(self, context: MoveContext) -> list[AgentTool]:
        return []
