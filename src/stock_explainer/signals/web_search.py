"""Searchable signal: general web search through OpenRouter's built-in web search tool.

A second news source next to Exa. Each `search_web` call is one small OpenRouter request
(about a cent) whose cited pages become evidence. Unlike Exa it has no publish-date filter,
so the agent puts the date in the query.
"""

from typing import Any, Protocol

from stock_explainer.domain import EvidenceItem, MoveContext, SourceType
from stock_explainer.llm import ToolSpec
from stock_explainer.llm.base import WebSearchResult
from stock_explainer.signals.base import AgentTool, SignalSource


class WebSearcher(Protocol):
    def search_web(self, query: str, max_results: int) -> list[WebSearchResult]: ...


class WebSearchError(Exception):
    pass


SEARCH_WEB_TOOL = ToolSpec(
    name="search_web",
    description=(
        "Search the whole web for pages about a topic (news sites, company releases, "
        "regulators). Has no date filter, so include the date or month in the query. Use it "
        "alongside search_news, for example when news search finds little. Results include "
        "an evidence id to cite in submit_findings."
    ),
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string", "description": "Search query."}},
        "required": ["query"],
        "additionalProperties": False,
    },
)


class WebSearchSource(SignalSource):
    name = "web_search"

    def __init__(self, searcher: WebSearcher, max_results: int):
        self._searcher = searcher
        self._max_results = max_results

    def tools(self, context: MoveContext) -> list[AgentTool]:
        return [AgentTool(spec=SEARCH_WEB_TOOL, handler=self.search)]

    def search(self, tool_input: dict[str, Any]) -> list[EvidenceItem]:
        query = str(tool_input.get("query", "")).strip()
        if not query:
            raise WebSearchError("query must not be empty")
        return [
            EvidenceItem(
                source_type=SourceType.NEWS,
                source_name=self.name,
                uri=result.url,
                title=result.title,
                excerpt=result.snippet,
            )
            for result in self._searcher.search_web(query, self._max_results)
        ]
