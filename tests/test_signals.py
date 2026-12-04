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
from stock_explainer.signals.web_search import parse_web_search_result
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
    block = {
        "type": "web_search_tool_result",
        "content": [
            {"type": "web_search_result", "url": "https://x.com/a", "title": "A", "page_age": "1d"},
            {"type": "web_search_result", "url": "https://x.com/b", "title": None},
        ],
    }

    items = parse_web_search_result(block)

    assert [(i.uri, i.title) for i in items] == [
        ("https://x.com/a", "A"),
        ("https://x.com/b", "https://x.com/b"),
    ]


def test_web_search_error_result_yields_no_evidence():
    assert parse_web_search_result({"content": {"error_code": "max_uses_exceeded"}}) == []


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
    assert config.provider is None and config.model is None  # same as the orchestrator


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


def no_provider(kind, model):
    raise AssertionError("no specialist should be built")


def test_registry_builds_sources_in_configured_order(tmp_path):
    settings = Settings(
        llm_provider="anthropic",
        signal_sources="web_search,market_context,exa",
        exa_api_key="k",
        specialists_file=tmp_path / "none.yaml",
    )

    assert [s.name for s in build_signal_sources(settings, no_provider)] == [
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


def test_registry_skips_web_search_unless_the_provider_is_anthropic():
    settings = Settings(llm_provider="openrouter", signal_sources="market_context,web_search")

    assert [s.name for s in build_signal_sources(settings, no_provider)] == ["market_context"]


def test_registry_builds_specialists_with_the_factory(tmp_path):
    path = tmp_path / "specialists.yaml"
    path.write_text(
        "- name: semis_analyst\n  description: d\n  system_prompt: p\n"
        "  provider: anthropic\n  model: claude-sonnet-5-5\n"
    )
    requested = []

    def factory(kind, model):
        requested.append((kind, model))
        return FakeModelClient({})

    settings = Settings(signal_sources="specialists", specialists_file=path)
    [source] = build_signal_sources(settings, factory)

    assert source.name == "specialist:semis_analyst"
    assert requested == [("anthropic", "claude-sonnet-5-5")]


# --- chat model settings -------------------------------------------------------------


def test_chat_defaults_to_an_openai_model_through_openrouter():
    settings = Settings()

    assert settings.chat_provider == "openrouter"
    assert settings.resolved_chat_model.startswith("openai/")


def test_chat_model_can_be_overridden():
    settings = Settings(chat_provider="anthropic", chat_model=None)

    assert settings.resolved_chat_model == "claude-opus-5-5"
    assert Settings(chat_model="openai/gpt-6.2-astra").resolved_chat_model == "openai/gpt-6.2-astra"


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
