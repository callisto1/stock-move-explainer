"""Searchable signal: Anthropic's server-side web search tool.

Runs on Anthropic's side, so it is only available with the `anthropic` model provider. We
only turn its result blocks into evidence.
"""

from typing import Any

from stock_explainer.domain import EvidenceItem, MoveContext, SourceType
from stock_explainer.signals.base import AgentTool, SignalSource


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def parse_web_search_result(block: Any) -> list[EvidenceItem]:
    content = _field(block, "content")
    if not isinstance(content, list):  # an error result is an object, not a list
        return []
    items = []
    for result in content:
        url = _field(result, "url")
        if not url:
            continue
        items.append(
            EvidenceItem(
                source_type=SourceType.NEWS,
                source_name="web_search",
                uri=url,
                title=_field(result, "title") or url,
                published_at=_field(result, "page_age"),
            )
        )
    return items


class WebSearchSource(SignalSource):
    name = "web_search"

    def __init__(self, max_uses: int):
        self._max_uses = max_uses

    def tools(self, context: MoveContext) -> list[AgentTool]:
        return [
            AgentTool(
                server_definition={
                    "type": "web_search_20260209",
                    "name": "web_search",
                    "max_uses": self._max_uses,
                },
                parse_server_result=parse_web_search_result,
            )
        ]
