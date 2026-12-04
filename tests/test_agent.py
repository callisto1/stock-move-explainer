from datetime import date

import pytest

from stock_explainer.domain import (
    CompanyProfile,
    DetectedMove,
    EvidenceItem,
    MoveContext,
    PrimaryDriver,
    SourceType,
)
from stock_explainer.explainer.agent import ExplainerAgent, ExplanationError
from stock_explainer.llm import AssistantTurn, StopReason, ToolCall, ToolSpec
from stock_explainer.signals.base import AgentTool, SignalSource
from stock_explainer.signals.market_context import MarketContextSource
from stock_explainer.signals.web_search import WebSearchSource
from tests.fakes import FakeProvider

CONTEXT = MoveContext(
    company=CompanyProfile("NVDA", "NVIDIA", "Technology", "Semiconductors"),
    move=DetectedMove(date(2026, 3, 3), 100.0, 106.0, 6.0),
    market_pct_change=0.2,
    sector_etf="XLK",
    sector_pct_change=1.5,
)


class FakeNewsSource(SignalSource):
    name = "fake_news"

    def __init__(self, items=None, error: Exception | None = None):
        self.items = items or [EvidenceItem(SourceType.NEWS, "fake_news", "https://n/1", "Beat")]
        self.error = error
        self.queries = []

    def tools(self, context):
        spec = ToolSpec("search_news", "Search news.", {"type": "object", "properties": {}})
        return [AgentTool(spec=spec, handler=self._search)]

    def _search(self, tool_input):
        self.queries.append(tool_input)
        if self.error:
            raise self.error
        return self.items


class BrokenPushedSource(SignalSource):
    name = "broken"

    def collect(self, context):
        raise RuntimeError("feed down")


def call(name: str, arguments: dict, id: str = "c1") -> ToolCall:
    return ToolCall(id, name, arguments)


def tool_turn(*calls: ToolCall, server_results=()) -> AssistantTurn:
    return AssistantTurn(
        StopReason.TOOL_USE, tool_calls=list(calls), server_tool_results=list(server_results)
    )


def submit(*evidence, driver="company", summary="Earnings beat.") -> AssistantTurn:
    return tool_turn(
        call(
            "submit_findings",
            {
                "summary": summary,
                "primary_driver": driver,
                "evidence": [
                    {"ref": ref, "category": cat, "relevance_score": score, "rationale": "because"}
                    for ref, cat, score in evidence
                ],
            },
            id="submit",
        )
    )


def agent(provider, sources, max_turns=6):
    return ExplainerAgent(provider, max_turns=max_turns, sources=sources)


def last_tool_results(provider):
    """Tool results the model saw on its second step."""
    kind, results = provider.snapshots[1][-1]
    assert kind == "tool_results"
    return results


def test_agent_searches_then_submits_ranked_findings():
    news = FakeNewsSource()
    provider = FakeProvider(
        [
            tool_turn(call("search_news", {"query": "nvidia earnings"}, id="t1")),
            submit(("E2", "company", 0.9), ("E1", "macro", 0.3)),
        ]
    )

    explanation = agent(provider, [MarketContextSource(), news]).explain(CONTEXT)

    assert news.queries == [{"query": "nvidia earnings"}]
    assert [(e.rank, e.item.uri) for e in explanation.evidence] == [
        (1, "https://n/1"),
        (2, "market://NVDA/2026-03-03"),
    ]
    assert explanation.primary_driver is PrimaryDriver.COMPANY
    assert explanation.sources_consulted == ["market_context", "fake_news"]
    conversation = provider.conversations[0]
    # The pushed market evidence is shown to the model up front, with its id.
    [(role, brief)] = conversation.messages[:1]
    assert role == "user" and "E1" in brief and "relative to the market" in brief
    # Search results go back to the model with citable ids.
    [result] = provider.snapshots[1][-1][1]
    assert result.call_id == "t1" and "E2" in result.content and not result.is_error


def test_offered_tools_are_each_source_tool_plus_submit_findings():
    provider = FakeProvider([submit()])

    agent(provider, [FakeNewsSource()]).explain(CONTEXT)

    assert [t.name for t in provider.conversations[0].tools] == ["search_news", "submit_findings"]


def test_provider_run_tools_are_skipped_when_the_provider_cannot_run_them():
    provider = FakeProvider([submit()], supports_server_tools=False)

    agent(provider, [WebSearchSource(max_uses=3)]).explain(CONTEXT)

    assert provider.conversations[0].server_tools == []


def test_web_search_results_can_be_cited_by_url_when_supported():
    block = {"content": [{"url": "https://w/1", "title": "Fed hikes"}]}
    provider = FakeProvider(
        [
            AssistantTurn(
                StopReason.TOOL_USE,
                tool_calls=[submit(("https://w/1", "macro", 0.8), driver="macro").tool_calls[0]],
                server_tool_results=[("web_search", block)],
            )
        ],
        supports_server_tools=True,
    )

    explanation = agent(provider, [WebSearchSource(max_uses=3)]).explain(CONTEXT)

    assert provider.conversations[0].server_tools[0]["name"] == "web_search"
    assert [e.item.uri for e in explanation.evidence] == ["https://w/1"]
    assert explanation.sources_consulted == ["web_search"]


def test_made_up_citations_are_dropped():
    provider = FakeProvider([submit(("https://invented", "company", 0.9))])

    explanation = agent(provider, [FakeNewsSource()]).explain(CONTEXT)

    assert explanation.evidence == []
    assert explanation.primary_driver is PrimaryDriver.UNCLEAR


def test_failing_tool_is_reported_to_the_model_and_the_run_continues():
    provider = FakeProvider(
        [tool_turn(call("search_news", {"query": "x"})), submit(driver="unclear")]
    )

    agent(provider, [FakeNewsSource(error=RuntimeError("rate limited"))]).explain(CONTEXT)

    [result] = last_tool_results(provider)
    assert result.is_error and "rate limited" in result.content


def test_unknown_tool_is_reported_as_an_error():
    provider = FakeProvider([tool_turn(call("launch_rockets", {})), submit()])

    agent(provider, []).explain(CONTEXT)

    [result] = last_tool_results(provider)
    assert result.is_error


def test_a_failing_pushed_source_is_skipped():
    provider = FakeProvider([submit()])

    explanation = agent(provider, [BrokenPushedSource(), MarketContextSource()]).explain(CONTEXT)

    assert explanation.sources_consulted == ["market_context"]


def test_agent_is_nudged_if_it_stops_without_submitting():
    provider = FakeProvider([AssistantTurn(StopReason.END, text="It was earnings."), submit()])

    agent(provider, []).explain(CONTEXT)

    role, nudge = provider.snapshots[1][-1]
    assert role == "user" and "submit_findings" in nudge


def test_paused_turn_is_resumed_without_adding_a_message():
    provider = FakeProvider([AssistantTurn(StopReason.PAUSED), submit()])

    agent(provider, []).explain(CONTEXT)

    assert provider.snapshots[1][-1][0] == "assistant"


def test_gives_up_after_max_turns():
    provider = FakeProvider([AssistantTurn(StopReason.END, text="hmm")] * 3)

    with pytest.raises(ExplanationError, match="did not submit"):
        agent(provider, [], max_turns=3).explain(CONTEXT)


def test_refusal_is_an_error():
    provider = FakeProvider([AssistantTurn(StopReason.REFUSAL)])

    with pytest.raises(ExplanationError, match="declined"):
        agent(provider, []).explain(CONTEXT)


def test_brief_asks_the_agent_to_consult_available_specialists():
    class FakeSpecialist(SignalSource):
        name = "specialist:semis"

        def tools(self, context):
            spec = ToolSpec("consult_semis", "Semis view.", {"type": "object", "properties": {}})
            return [AgentTool(spec=spec, handler=lambda _: [])]

    provider = FakeProvider([submit()])

    agent(provider, [FakeSpecialist()]).explain(CONTEXT)

    [(_, brief)] = provider.conversations[0].messages[:1]
    assert "consult_semis" in brief and "specialist" in brief.lower()


def test_brief_does_not_mention_specialists_when_there_are_none():
    provider = FakeProvider([submit()])

    agent(provider, [FakeNewsSource()]).explain(CONTEXT)

    [(_, brief)] = provider.conversations[0].messages[:1]
    assert "specialist" not in brief.lower()
