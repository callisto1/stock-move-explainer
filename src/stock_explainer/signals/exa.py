"""Searchable signal: Exa news search, which supports real published-date filters."""

from datetime import date, timedelta
from typing import Any

import httpx

from stock_explainer.domain import EvidenceItem, MoveContext, SourceType
from stock_explainer.llm import ToolSpec
from stock_explainer.signals.base import AgentTool, SignalSource

EXA_SEARCH_URL = "https://api.exa.ai/search"
EXCERPT_MAX_CHARACTERS = 1200


class ExaSearchError(Exception):
    pass


class ExaNewsSource(SignalSource):
    name = "exa"

    def __init__(
        self, api_key: str, results_per_query: int, http_client: httpx.Client | None = None
    ):
        self._api_key = api_key
        self._results_per_query = results_per_query
        self._http = http_client or httpx.Client(timeout=30.0)

    def tools(self, context: MoveContext) -> list[AgentTool]:
        default_start = (context.move.date - timedelta(days=3)).isoformat()
        default_end = (context.move.date + timedelta(days=1)).isoformat()
        return [
            AgentTool(
                spec=ToolSpec(
                    name="search_news",
                    description=(
                        "Search news articles published within a date range (Exa). Use it for "
                        "company news, competitor or industry news, and macro or political news. "
                        "Run separate, specific queries for each angle. Results include an "
                        "evidence id to cite in submit_findings. Suggested range for this move: "
                        f"{default_start} to {default_end}."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query."},
                            "start_date": {
                                "type": "string",
                                "description": "Earliest publish date, YYYY-MM-DD.",
                            },
                            "end_date": {
                                "type": "string",
                                "description": "Latest publish date, YYYY-MM-DD.",
                            },
                        },
                        "required": ["query", "start_date", "end_date"],
                        "additionalProperties": False,
                    },
                ),
                handler=self.search,
            )
        ]

    def search(self, tool_input: dict[str, Any]) -> list[EvidenceItem]:
        query = str(tool_input.get("query", "")).strip()
        if not query:
            raise ExaSearchError("query must not be empty")
        start = _parse_date(tool_input.get("start_date"), "start_date")
        end = _parse_date(tool_input.get("end_date"), "end_date")
        if end < start:
            raise ExaSearchError("end_date must not be before start_date")

        response = self._http.post(
            EXA_SEARCH_URL,
            headers={"x-api-key": self._api_key},
            json={
                "query": query,
                "numResults": self._results_per_query,
                "category": "news",
                "startPublishedDate": f"{start.isoformat()}T00:00:00.000Z",
                "endPublishedDate": f"{end.isoformat()}T23:59:59.999Z",
                "contents": {"highlights": {"maxCharacters": EXCERPT_MAX_CHARACTERS}},
            },
        )
        if response.status_code != 200:
            raise ExaSearchError(f"Exa returned HTTP {response.status_code}: {response.text[:200]}")
        return [_to_evidence(result) for result in response.json().get("results", [])]


def _parse_date(value: Any, field: str) -> date:
    try:
        return date.fromisoformat(str(value))
    except ValueError as error:
        raise ExaSearchError(f"{field} must be YYYY-MM-DD, got {value!r}") from error


def _to_evidence(result: dict[str, Any]) -> EvidenceItem:
    highlights = result.get("highlights") or []
    excerpt = " … ".join(highlights) if highlights else (result.get("text") or None)
    published = result.get("publishedDate")
    return EvidenceItem(
        source_type=SourceType.NEWS,
        source_name="exa",
        uri=result["url"],
        title=result.get("title") or result["url"],
        published_at=published[:10] if published else None,
        excerpt=excerpt[:EXCERPT_MAX_CHARACTERS] if excerpt else None,
        metadata={"author": result.get("author")} if result.get("author") else {},
    )
