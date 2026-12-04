import json
from datetime import date

import httpx
import pytest

from stock_explainer.config import Settings
from stock_explainer.domain import CompanyProfile, DetectedMove, MoveContext, SourceType
from stock_explainer.signals.exa import ExaNewsSource, ExaSearchError
from stock_explainer.signals.market_context import MarketContextSource
from stock_explainer.signals.registry import UnknownSignalSourceError, build_signal_sources
from stock_explainer.signals.specialists import (
    SpecialistConfig,
    SpecialistConfigError,
    SpecialistSource,
    load_specialist_configs,
)
from stock_explainer.signals.web_search import WebSearchError, WebSearchSource
from tests.fakes import FakeModelClient


def context(market: float | None = -0.5, sector: float | None = 1.0) -> MoveContext:
    return MoveContext(
        company=CompanyProfile("NVDA", "NVIDIA", "Technology", "Semiconductors"),
        move=DetectedMove(date(2026, 3, 3), 100.0, 104.0, 4.0),
        market_pct_change=market,
        sector_etf="XLK" if sector is not None else None,
        sector_pct_change=sector,
    )


# --- market context ------------------------------------------------------------------


def test_market_context_describes_relative_move():
    [item] = MarketContextSource().collect(context(market=-0.5, sector=1.0))

    assert item.source_type is SourceType.MARKET_DATA
    assert item.uri == "market://NVDA/2026-03-03"
    assert "+4.50% relative to the market" in item.excerpt
    assert "XLK" in item.excerpt


def test_market_context_without_benchmarks_adds_nothing():
    assert MarketContextSource().collect(context(market=None, sector=None)) == []


# --- web search ----------------------------------------------------------------------


def test_web_search_results_become_news_evidence():
    from stock_explainer.llm.base import WebSearchResult
    from tests.fakes import FakeWebSearcher

    searcher = FakeWebSearcher(
        [
            WebSearchResult("https://x.com/a", "A", "snippet"),
            WebSearchResult("https://x.com/b", "https://x.com/b", None),
        ]
    )
    [tool] = WebSearchSource(searcher, max_results=5).tools(context())

    items = tool.handler({"query": "Nvidia November 2026"})

    assert tool.name == "search_web"
    assert searcher.queries == [("Nvidia November 2026", 5)]
    assert [(i.uri, i.source_type, i.source_name, i.excerpt) for i in items] == [
        ("https://x.com/a", SourceType.NEWS, "web_search", "snippet"),
        ("https://x.com/b", SourceType.NEWS, "web_search", None),
    ]


def test_web_search_rejects_an_empty_query_without_searching():
    from tests.fakes import FakeWebSearcher

    searcher = FakeWebSearcher()

    with pytest.raises(WebSearchError):
        WebSearchSource(searcher, max_results=5).search({"query": "  "})
    assert searcher.queries == []


# --- exa -----------------------------------------------------------------------------


def exa_source(handler) -> ExaNewsSource:
    return ExaNewsSource("key", 3, httpx.Client(transport=httpx.MockTransport(handler)))


def test_exa_sends_date_filters_and_maps_results():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["key"] = request.headers["x-api-key"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "url": "https://news/1",
                        "title": "Nvidia beats",
                        "publishedDate": "2026-03-03T12:00:00.000Z",
                        "highlights": ["Revenue rose", "Guidance raised"],
                    }
                ]
            },
        )

    [item] = exa_source(handler).search(
        {"query": "Nvidia earnings", "start_date": "2026-03-01", "end_date": "2026-03-04"}
    )

    assert seen["key"] == "key"
    assert seen["body"]["category"] == "news"
    assert seen["body"]["startPublishedDate"] == "2026-03-01T00:00:00.000Z"
    assert seen["body"]["endPublishedDate"] == "2026-03-04T23:59:59.999Z"
    assert item.published_at == "2026-03-03"
    assert item.excerpt == "Revenue rose … Guidance raised"


@pytest.mark.parametrize(
    "tool_input",
    [
        {"query": "", "start_date": "2026-03-01", "end_date": "2026-03-04"},
        {"query": "x", "start_date": "March 1", "end_date": "2026-03-04"},
        {"query": "x", "start_date": "2026-03-05", "end_date": "2026-03-04"},
    ],
)
def test_exa_rejects_bad_input_without_calling_the_api(tool_input):
    def handler(request):
        raise AssertionError("should not be called")

    with pytest.raises(ExaSearchError):
        exa_source(handler).search(tool_input)


def test_exa_http_error_is_raised_as_search_error():
    source = exa_source(lambda request: httpx.Response(401, text="bad key"))

    with pytest.raises(ExaSearchError, match="401"):
        source.search({"query": "x", "start_date": "2026-03-01", "end_date": "2026-03-04"})


# --- specialists ---------------------------------------------------------------------


def specialist(sectors=(), tickers=(), answer=None) -> tuple[SpecialistSource, FakeModelClient]:
    client = FakeModelClient(
        answer
        or {
            "assessment": "Export rules hit China sales.",
            "likely_drivers": [
                {"category": "macro", "claim": "New export controls", "confidence": 0.7}
            ],
            "cited_sources": [{"title": "Maybe real", "url": "https://unverified"}],
        }
    )
    config = SpecialistConfig(
        name="semis_analyst",
        description="Semis expert.",
        system_prompt="You know chips.",
        sectors=list(sectors),
        tickers=list(tickers),
    )
    return SpecialistSource(config, client, timeout_seconds=5), client


def test_specialist_offers_a_tool_only_when_it_applies():
    applies, _ = specialist(sectors=["Technology"])
    other, _ = specialist(sectors=["Energy"])
    everyone, _ = specialist()

    assert [t.name for t in applies.tools(context())] == ["consult_semis_analyst"]
    assert other.tools(context()) == []
    assert len(everyone.tools(context())) == 1


def test_specialist_answer_is_model_analysis_with_unverified_citations_kept_as_metadata():
    source, client = specialist()
    [tool] = source.tools(context())

    [item] = tool.handler({"question": "Was this export controls?"})

    assert item.source_type is SourceType.MODEL_ANALYSIS
    assert item.source_name == "semis_analyst"
    assert "New export controls" in item.excerpt
    assert item.metadata["unverified_cited_sources"][0]["url"] == "https://unverified"
    assert "Was this export controls?" in client.prompts[0]["user"]
    assert client.prompts[0]["system"] == "You know chips."


def test_load_specialists_from_yaml(tmp_path):
    (tmp_path / "semis.md").write_text("You know chips.")
    path = tmp_path / "specialists.yaml"
    path.write_text(
        "- name: semis_analyst\n"
        "  description: Semis expert\n"
        "  system_prompt_file: semis.md\n"
        "  applies_to: {sectors: [Technology], tickers: [nvda]}\n"
    )

    [config] = load_specialist_configs(path)

    assert config.system_prompt == "You know chips."
    assert config.tickers == ["NVDA"]
    assert config.model is None  # same model as the orchestrator


def test_missing_specialists_file_means_no_specialists(tmp_path):
    assert load_specialist_configs(tmp_path / "nope.yaml") == []


@pytest.mark.parametrize(
    "yaml_text",
    [
        "name: not_a_list",
        "- name: Bad Name\n  description: d\n  system_prompt: p",
        "- name: ok\n  description: d",
    ],
)
def test_invalid_specialist_config_is_rejected(tmp_path, yaml_text):
    path = tmp_path / "specialists.yaml"
    path.write_text(yaml_text)

    with pytest.raises(SpecialistConfigError):
        load_specialist_configs(path)


# --- registry ------------------------------------------------------------------------


def no_provider(model):
    raise AssertionError("no specialist should be built")


def test_registry_builds_sources_in_configured_order(tmp_path):
    from tests.fakes import FakeWebSearcher

    settings = Settings(
        signal_sources="web_search,market_context,exa",
        exa_api_key="k",
        specialists_file=tmp_path / "none.yaml",
    )

    assert [s.name for s in build_signal_sources(settings, no_provider, FakeWebSearcher)] == [
        "web_search",
        "market_context",
        "exa",
    ]


def test_registry_skips_exa_without_a_key():
    settings = Settings(signal_sources="market_context,exa", exa_api_key=None)

    assert [s.name for s in build_signal_sources(settings, no_provider)] == ["market_context"]


def test_registry_rejects_unknown_source():
    with pytest.raises(UnknownSignalSourceError):
        build_signal_sources(Settings(signal_sources="market_context,telepathy"), no_provider)


def test_registry_skips_web_search_without_a_searcher():
    settings = Settings(signal_sources="market_context,web_search")

    assert [s.name for s in build_signal_sources(settings, no_provider)] == ["market_context"]


def test_registry_builds_specialists_with_the_factory(tmp_path):
    path = tmp_path / "specialists.yaml"
    path.write_text(
        "- name: semis_analyst\n  description: d\n  system_prompt: p\n"
        "  model: openai/gpt-6.2-astra\n"
    )
    requested = []

    def factory(model):
        requested.append(model)
        return FakeModelClient({})

    settings = Settings(signal_sources="specialists", specialists_file=path)
    [source] = build_signal_sources(settings, factory)

    assert source.name == "specialist:semis_analyst"
    assert requested == ["openai/gpt-6.2-astra"]


# --- chat model settings -------------------------------------------------------------


def test_chat_defaults_to_an_openai_model_and_can_be_overridden():
    assert Settings().chat_model.startswith("openai/")
    assert Settings(chat_model="openai/gpt-6.2-astra").chat_model == "openai/gpt-6.2-astra"


def test_web_search_is_a_default_news_source():
    assert "web_search" in Settings().enabled_signal_sources


def test_news_tool_definition_is_the_same_for_every_move_so_it_can_be_cached():
    source = ExaNewsSource("key", 3)
    other = MoveContext(
        company=CompanyProfile("AMD", "AMD", "Technology", "Semiconductors"),
        move=DetectedMove(date(2025, 1, 9), 100.0, 90.0, -10.0),
        market_pct_change=None,
        sector_etf=None,
        sector_pct_change=None,
    )

    assert source.tools(context())[0].spec == source.tools(other)[0].spec
