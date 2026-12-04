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


@dataclass(frozen=True)
class AgentTool:
    """A tool offered to the agent: its definition, and the handler we run when the model
    calls it. The handler returns the evidence it found."""

    spec: ToolSpec
    handler: ToolHandler

    @property
    def name(self) -> str:
        return self.spec.name


class SignalSource:
    name: str = "unnamed"

    def collect(self, context: MoveContext) -> list[EvidenceItem]:
        return []

    def tools(self, context: MoveContext) -> list[AgentTool]:
        return []
