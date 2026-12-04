"""Regression tests for findings from the adversarial review."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

from stock_explainer.config import Settings
from stock_explainer.domain import (
    CompanyProfile,
    DetectedMove,
    EvidenceItem,
    MovementStatus,
    PriceBar,
    SourceType,
)
from stock_explainer.explainer.agent import ExplainerAgent
from stock_explainer.explainer.ledger import EvidenceLedger, rank_findings
from stock_explainer.llm import AssistantTurn, ModelError, StopReason, ToolCall
from stock_explainer.llm.openrouter import OPENROUTER_URL, OpenRouterProvider
from stock_explainer.movements import detect_moves
from stock_explainer.prices import PriceService, market_today
from stock_explainer.reports import ReportService
from stock_explainer.storage import Repository
from stock_explainer.tickers import InvalidTickerError, normalize_ticker
from tests.fakes import FakeExplainer, FakePriceProvider, FakeProvider
from tests.test_agent import CONTEXT, FakeNewsSource


def bar(day: int, close: float) -> PriceBar:
    return PriceBar(date(2026, 1, day), close, close, close, close, 1)


# 1. A truncated or empty submit_findings must not be stored as a final explanation.


def submit_call(arguments: dict) -> ToolCall:
    return ToolCall("s", "submit_findings", arguments)


def test_empty_submission_is_rejected_and_the_agent_asked_again():
    good = {"summary": "Earnings beat.", "primary_driver": "company", "evidence": []}
    provider = FakeProvider(
        [
            AssistantTurn(StopReason.TRUNCATED, tool_calls=[submit_call({})]),
            AssistantTurn(StopReason.TOOL_USE, tool_calls=[submit_call(good)]),
        ]
    )

    explanation = ExplainerAgent(provider, max_turns=4, sources=[FakeNewsSource()]).explain(CONTEXT)

    assert explanation.summary == "Earnings beat."
    role, results = provider.snapshots[1][-1]
    assert role == "tool_results" and results[0].is_error


# 2. A failed refresh must keep the previous good explanation visible.


def test_failed_refresh_keeps_the_previous_explanation(tmp_path):
    provider = FakePriceProvider()
    provider.add("NVDA", [bar(5, 100.0), bar(6, 105.0)], CompanyProfile("NVDA", "N", None, None))
    repo = Repository(tmp_path / "t.db")
    explainer = FakeExplainer()
    service = ReportService(
        Settings(),
        repo,
        PriceService(repo, provider, today=lambda: date(2026, 1, 9)),
        explainer,
        today=lambda: date(2026, 1, 9),
    )
    service.build_report("NVDA", date(2026, 1, 5), date(2026, 1, 6))

    explainer.error = ModelError("provider down")
    [movement] = service.refresh("NVDA", date(2026, 1, 5), date(2026, 1, 6)).movements

    assert movement.status is MovementStatus.EXPLAINED
    assert movement.explanation.summary == "Earnings beat."
    assert movement.error == "provider down"


# 3. A split after prices were cached must not create a fake move.


def test_split_after_caching_refetches_history_on_the_new_basis(tmp_path):
    provider = FakePriceProvider()
    provider.add("NVDA", [bar(5, 200.0), bar(6, 202.0)], CompanyProfile("NVDA", "N", None, None))
    repo = Repository(tmp_path / "t.db")
    today = {"value": date(2026, 1, 7)}
    service = PriceService(repo, provider, today=lambda: today["value"])
    service.get_bars("NVDA", date(2026, 1, 5), date(2026, 1, 6))

    # A 2:1 split: the provider now reports all history halved.
    provider.add("NVDA", [bar(5, 100.0), bar(6, 101.0), bar(7, 101.5), bar(8, 102.0)])
    today["value"] = date(2026, 1, 9)
    bars = service.get_bars("NVDA", date(2026, 1, 5), date(2026, 1, 8))

    assert [b.close for b in bars] == [100.0, 101.0, 101.5, 102.0]
    assert detect_moves(bars, 2.0) == []


# 4. "Today" is the US market date, not the server's local date.


def test_market_today_uses_new_york_time():
    # 03:00 in Tokyo on Jan 7 is still Jan 6 in New York.
    tokyo = datetime(2026, 1, 7, 3, 0, tzinfo=ZoneInfo("Asia/Tokyo"))

    assert market_today(now=tokyo) == date(2026, 1, 6)


# 6. Non-ASCII input must not be case-folded into a real ticker.


@pytest.mark.parametrize("raw", ["ß", "ﬁ", "ı", "ＮＶＤＡ"])
def test_non_ascii_tickers_are_rejected(raw):
    with pytest.raises(InvalidTickerError):
        normalize_ticker(raw)


# 8. A non-JSON 200 from OpenRouter is a model error, not a crash.


def test_openrouter_non_json_200_is_a_model_error():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text="<html>gateway</html>")
    )
    provider = OpenRouterProvider("k", "m", http_client=httpx.Client(transport=transport))
    assert OPENROUTER_URL

    with pytest.raises(ModelError):
        provider.start("s", [("user", "u")], []).step()


# Smaller gaps.


def test_evidence_ids_are_case_insensitive():
    ledger = EvidenceLedger()
    ledger.register([EvidenceItem(SourceType.NEWS, "exa", "https://a", "A")])

    assert ledger.resolve("e1").uri == "https://a"


def test_malformed_evidence_entries_are_skipped_not_fatal():
    ledger = EvidenceLedger()
    ledger.register([EvidenceItem(SourceType.NEWS, "exa", "https://a", "A")])
    findings = {
        "summary": "s",
        "primary_driver": "company",
        "evidence": [
            "E1",
            None,
            {"ref": "E1", "category": "company", "relevance_score": 0.5, "rationale": "r"},
        ],
    }

    assert len(rank_findings(findings, ledger, []).evidence) == 1


def test_re_detection_updates_the_stored_threshold(tmp_path):
    repo = Repository(tmp_path / "t.db")
    move = DetectedMove(date(2026, 1, 6), 100.0, 105.0, 5.0)
    repo.upsert_movement("NVDA", move, None, None, 2.0)

    repo.upsert_movement("NVDA", move, None, None, 4.0)

    assert repo.get_movement("NVDA", date(2026, 1, 6)).threshold_pct == 4.0
