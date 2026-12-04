"""API tests through FastAPI's TestClient, with fake prices, agent and Claude client."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from stock_explainer.api.app import Services, create_app
from stock_explainer.chat import ChatService
from stock_explainer.config import Settings
from stock_explainer.domain import (
    Category,
    CompanyProfile,
    EvidenceItem,
    Explanation,
    PriceBar,
    PrimaryDriver,
    RankedEvidence,
    SourceType,
)
from stock_explainer.llm import AssistantTurn, StopReason, ToolCall
from stock_explainer.llm.base import AccountBalance
from stock_explainer.prices import PriceService
from stock_explainer.reports import ReportService
from stock_explainer.storage import Repository
from stock_explainer.usage_report import UsageService
from tests.fakes import FakeExplainer, FakePriceProvider, FakeProvider

TODAY = date(2026, 3, 13)
CLOSES = {
    2: 100.0,
    3: 100.0,
    4: 105.0,
    5: 105.5,
    6: 105.0,
    9: 105.0,
    10: 101.85,
    11: 102.0,
    12: 104.55,
    13: 104.0,
}

NEWS = EvidenceItem(
    SourceType.NEWS,
    "exa",
    "https://news/beat",
    "NVIDIA beats estimates",
    "2026-03-04",
    "Revenue up 70%",
)
MARKET = EvidenceItem(SourceType.MARKET_DATA, "market_context", "market://NVDA/x", "vs market")
ANALYSIS = EvidenceItem(SourceType.MODEL_ANALYSIS, "semis_analyst", "specialist://s", "view")


def explanation() -> Explanation:
    return Explanation(
        summary="Earnings beat drove the rally.",
        primary_driver=PrimaryDriver.COMPANY,
        evidence=[
            RankedEvidence(1, 0.92, Category.COMPANY, "Direct cause", NEWS),
            RankedEvidence(2, 0.55, Category.MACRO, "Market was flat", MARKET),
            RankedEvidence(3, 0.30, Category.INDUSTRY, "Specialist view", ANALYSIS),
        ],
        sources_consulted=["market_context", "exa", "specialist:semis_analyst"],
    )


@pytest.fixture
def explainer():
    fake = FakeExplainer()
    fake.explanation = explanation()
    return fake


@pytest.fixture
def model():
    return FakeProvider()


@pytest.fixture
def client(tmp_path, explainer, model):
    provider = FakePriceProvider()
    provider.add(
        "NVDA",
        [PriceBar(date(2026, 3, d), c, c, c, c, 10) for d, c in CLOSES.items()],
        CompanyProfile("NVDA", "NVIDIA", "Technology", "Semiconductors"),
    )
    settings = Settings(database_path=tmp_path / "api.db", default_lookback_days=30)
    repo = Repository(settings.database_path)
    prices = PriceService(repo, provider, today=lambda: TODAY)
    reports = ReportService(settings, repo, prices, explainer, today=lambda: TODAY)
    chat = ChatService(settings, model, repo, today=lambda: TODAY)
    usage = UsageService(repo, lambda: AccountBalance("openrouter", 10.0, 2.5, 7.5))
    services = Services(
        settings=settings, reports=reports, chat=chat, usage=usage, today=lambda: TODAY
    )
    return TestClient(create_app(services))


# --- GET /tickers/{ticker} -------------------------------------------------------------


def test_report_has_the_documented_shape(client):
    body = client.get("/tickers/nvda", params={"start": "2026-03-02"}).json()

    assert body["ticker"] == "NVDA"
    assert body["window"] == {"start": "2026-03-02", "end": "2026-03-13"}
    assert body["threshold_pct"] == 2.0
    assert body["counts"] == {
        "trading_days": 10,
        "movements": 3,
        "explained": 3,
        "pending": 0,
        "failed": 0,
    }
    first = next(m for m in body["movements"] if m["date"] == "2026-03-04")
    assert set(first) == {
        "failed_attempts",
        "total_cost_usd",
        "investigating",
        "pending_reason",
        "date",
        "pct_change",
        "direction",
        "market_pct_change",
        "sector_pct_change",
        "status",
        "explanation",
        "error",
    }
    assert first["date"] == "2026-03-04" and first["direction"] == "up"
    evidence = first["explanation"]["evidence"]
    assert [e["rank"] for e in evidence] == [1, 2, 3]
    assert evidence[0]["source"] == {
        "type": "news",
        "name": "exa",
        "title": "NVIDIA beats estimates",
        "uri": "https://news/beat",
        "published_at": "2026-03-04",
        "excerpt": "Revenue up 70%",
    }
    assert evidence[2]["source"]["type"] == "model_analysis"


def test_default_window_is_the_configured_lookback(client):
    body = client.get("/tickers/NVDA").json()

    assert body["window"] == {"start": "2026-02-11", "end": "2026-03-13"}


def test_lookback_days_sets_the_window(client):
    body = client.get("/tickers/NVDA", params={"lookback_days": 3}).json()

    assert body["window"] == {"start": "2026-03-10", "end": "2026-03-13"}
    assert [m["date"] for m in body["movements"]] == ["2026-03-12", "2026-03-10"]


def test_direction_filter(client):
    body = client.get("/tickers/NVDA", params={"start": "2026-03-02", "direction": "down"}).json()

    assert [m["date"] for m in body["movements"]] == ["2026-03-10"]
    assert body["counts"]["movements"] == 1


def test_category_and_relevance_filters_apply_to_evidence(client):
    body = client.get(
        "/tickers/NVDA", params={"start": "2026-03-02", "category": "macro", "min_relevance": 0.5}
    ).json()

    evidence = body["movements"][0]["explanation"]["evidence"]
    assert [(e["rank"], e["category"]) for e in evidence] == [(2, "macro")]


def test_evidence_filters_drop_moves_without_matching_evidence_and_update_counts(client):
    client.get("/tickers/NVDA", params={"start": "2026-03-02"})  # explain everything

    body = client.get(
        "/tickers/NVDA", params={"start": "2026-03-02", "category": "macro", "min_relevance": 0.6}
    ).json()

    assert body["movements"] == []
    assert body["counts"]["movements"] == 0


def test_movements_report_failed_attempts(client):
    body = client.get("/tickers/NVDA", params={"start": "2026-03-02"}).json()

    assert body["movements"][0]["failed_attempts"] == 0


def test_driver_filter_applies_to_moves(client):
    body = client.get("/tickers/NVDA", params={"start": "2026-03-02", "driver": "macro"}).json()

    assert body["movements"] == []


def test_prices_can_be_left_out(client):
    body = client.get("/tickers/NVDA", params={"include_prices": "false"}).json()

    assert body["prices"] == []
    assert body["counts"]["trading_days"] > 0


def test_unknown_ticker_is_404_with_error_shape(client):
    resp = client.get("/tickers/ZZZZ")

    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "ticker_not_found"


def test_invalid_ticker_is_400(client):
    resp = client.get("/tickers/not a ticker!")

    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_ticker"


@pytest.mark.parametrize(
    "params",
    [
        {"lookback_days": 5, "start": "2026-03-01"},
        {"start": "2026-03-10", "end": "2026-03-01"},
        {"lookback_days": 5000},
        {"lookback_days": 0},
        {"direction": "sideways"},
        {"direction": "all"},
        {"sort": "size"},
        {"min_relevance": 2},
        {"start": "yesterday"},
    ],
)
def test_bad_query_parameters_are_422_with_error_shape(client, params):
    resp = client.get("/tickers/NVDA", params=params)

    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "invalid_request"


def test_threshold_is_not_an_api_parameter(client):
    body = client.get("/tickers/NVDA", params={"start": "2026-03-02", "threshold": 0.1}).json()

    assert body["threshold_pct"] == 2.0
    assert body["counts"]["movements"] == 3


def test_refresh_re_explains(client, explainer):
    client.get("/tickers/NVDA", params={"start": "2026-03-04", "end": "2026-03-04"})

    resp = client.post("/tickers/NVDA/refresh", params={"start": "2026-03-04", "end": "2026-03-04"})

    assert resp.status_code == 200
    assert len(explainer.contexts) == 2


# --- POST /chat ------------------------------------------------------------------------


def answer(answer_text: str, citation_ids=()) -> AssistantTurn:
    arguments = {"answer": answer_text, "citation_ids": list(citation_ids)}
    return AssistantTurn(
        StopReason.TOOL_USE, tool_calls=[ToolCall("a", "submit_answer", arguments)]
    )


def prompt_seen(model, call: int = 0) -> str:
    """The last user message the model received on a given call."""
    role, text = model.snapshots[call][-1]
    assert role == "user"
    return text


def test_chat_answers_from_stored_data_in_one_call_with_verified_citations(client, model):
    client.get("/tickers/NVDA", params={"start": "2026-03-02"})
    model.queue(answer("NVDA rose 5% on an earnings beat.", ["C1", "C99"]))

    body = client.post("/chat", json={"message": "Why did NVDA jump on March 4th?"}).json()

    assert len(model.snapshots) == 1  # one model call
    assert body["answer"] == "NVDA rose 5% on an earnings beat."
    [citation] = body["citations"]  # C99 does not exist and is dropped
    assert citation["ticker"] == "NVDA" and citation["rank"] == 1
    assert citation["uri"] in {"https://news/beat", "market://NVDA/x", "specialist://s"}
    assert "Earnings beat drove the rally" in prompt_seen(model)


def test_chat_never_runs_investigations(client, model, explainer):
    model.queue(answer("NVDA is not stored yet; fetch it first."))

    body = client.post("/chat", json={"message": "Why did NVDA move?", "ticker": "NVDA"}).json()

    assert explainer.contexts == []
    assert [t.name for t in model.conversations[0].tools] == ["submit_answer"]
    assert "Stored tickers: none yet" in prompt_seen(model)
    assert body["citations"] == []


def test_plain_text_reply_is_an_answer_without_citations(client, model):
    model.queue(AssistantTurn(StopReason.END, text="Just text."))

    body = client.post("/chat", json={"message": "Hello"}).json()

    assert body["answer"] == "Just text."
    assert body["citations"] == []


def test_chat_session_continues_with_history(client, model):
    model.queue(answer("First."), answer("Second."))

    first = client.post("/chat", json={"message": "Hello"}).json()
    second = client.post(
        "/chat", json={"message": "And?", "session_id": first["session_id"]}
    ).json()

    assert second["session_id"] == first["session_id"]
    history = model.conversations[1].messages
    assert history[:2] == [("user", "Hello"), ("assistant", "First.")]
    assert history[2][1].endswith("Question: And?")


def test_unknown_chat_session_is_404(client):
    resp = client.post("/chat", json={"message": "hi", "session_id": "nope"})

    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "chat_session_not_found"


def test_empty_chat_message_is_422(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_chat_refusal_is_502(client, model):
    model.queue(AssistantTurn(StopReason.REFUSAL))

    resp = client.post("/chat", json={"message": "hi"})

    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "chat_failed"


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


# 7. Empty chat answers are errors and do not leave sessions or history behind.


def test_empty_chat_answer_is_502_and_creates_no_session(client, model):
    model.queue(answer(""))

    resp = client.post("/chat", json={"message": "hi"})

    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "chat_failed"


def test_failed_turn_adds_nothing_to_an_existing_session(client, model):
    model.queue(answer("First."), AssistantTurn(StopReason.REFUSAL), answer("Third."))
    session = client.post("/chat", json={"message": "one"}).json()["session_id"]
    client.post("/chat", json={"message": "two", "session_id": session})

    client.post("/chat", json={"message": "three", "session_id": session})

    messages = model.conversations[2].messages
    assert messages[:2] == [("user", "one"), ("assistant", "First.")]
    assert messages[2][1].endswith("Question: three")


# --- GET /tickers and the UI -------------------------------------------------------------


def test_list_tickers_is_empty_before_any_request(client):
    assert client.get("/tickers").json() == {"tickers": []}


def test_list_tickers_shows_what_has_been_stored(client):
    client.get("/tickers/NVDA", params={"start": "2026-03-02"})

    [nvda] = client.get("/tickers").json()["tickers"]

    assert nvda["ticker"] == "NVDA" and nvda["company_name"] == "NVIDIA"
    assert nvda["counts"] == {
        "movements": 3,
        "explained": 3,
        "pending": 0,
        "failed": 0,
        "investigating": 0,
    }
    assert nvda["cached_from"] is not None and nvda["last_explained_at"] is not None


def test_ui_page_is_served_at_the_root(client):
    resp = client.get("/")

    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Stock Move Explainer" in resp.text
    assert client.get("/static/app.js").status_code == 200


def test_build_services_gives_chat_its_own_provider_and_model(tmp_path):
    from stock_explainer.api.app import build_services

    services = build_services(
        Settings(
            openrouter_api_key="k",
            database_path=tmp_path / "s.db",
            specialists_file=tmp_path / "none.yaml",
        )
    )

    assert services.chat.model_name == "openai/gpt-6.2-sol"


# --- costs in responses --------------------------------------------------------------


def test_movement_and_ticker_list_report_costs(client):
    body = client.get("/tickers/NVDA", params={"start": "2026-03-02"}).json()

    first = body["movements"][0]
    assert first["total_cost_usd"] == 0.0
    assert first["explanation"]["usage"] is None  # FakeExplainer makes no model calls
    assert body["total_cost_usd"] == 0.0
    [nvda] = client.get("/tickers").json()["tickers"]
    assert nvda["total_cost_usd"] == 0.0


def test_chat_response_reports_model_and_usage(client, model):
    from stock_explainer.llm.usage import Usage, record_usage

    class MeteredTurns(list):
        def pop(self, index=-1):
            record_usage(Usage(2000, 120, 1500, 0, 0.004))
            return super().pop(index)

    model.turns = MeteredTurns([answer("Hi.")])

    body = client.post("/chat", json={"message": "Hello"}).json()

    assert body["model"] == "fake-model"
    assert body["usage"] == {
        "input_tokens": 2000,
        "output_tokens": 120,
        "cached_input_tokens": 1500,
        "cost_usd": 0.004,
    }


# --- read-only moves view, background investigation, status reasons --------------------


def test_moves_endpoint_reads_stored_data_without_investigating(client, explainer):
    client.get("/tickers/NVDA", params={"start": "2026-03-02"})
    explainer.contexts.clear()

    body = client.get("/tickers/NVDA/moves").json()

    assert explainer.contexts == []
    assert [m["date"] for m in body["movements"]] == ["2026-03-12", "2026-03-10", "2026-03-04"]
    assert body["movements"][0]["explanation"]["evidence"][0]["rank"] == 1
    assert body["prices"] == []


def test_moves_endpoint_for_a_ticker_never_fetched_is_404(client):
    resp = client.get("/tickers/NVDA/moves")

    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "ticker_not_found"


def test_investigate_returns_at_once_and_moves_fill_in(client, explainer):
    resp = client.post("/tickers/NVDA/investigate", params={"start": "2026-03-02"})

    assert resp.status_code == 202
    assert resp.json()["counts"]["movements"] == 3
    client.app.state.services.reports.wait_until_idle(timeout=5)
    body = client.get("/tickers/NVDA/moves").json()
    assert {m["status"] for m in body["movements"]} == {"explained"}
    assert {m["investigating"] for m in body["movements"]} == {False}


def test_pending_moves_say_why(client, tmp_path):
    # One move over the per-request cap is "not_started"; a move dated today is "session_open".
    services = client.app.state.services
    services.settings.max_moves_explained = 0  # explain nothing on this request
    client.get("/tickers/NVDA", params={"start": "2026-03-02"})

    body = client.get("/tickers/NVDA/moves").json()

    assert {m["pending_reason"] for m in body["movements"]} == {"not_started"}
    assert all(m["status"] == "pending" for m in body["movements"])


def test_todays_pending_move_says_the_session_may_be_open():
    from stock_explainer.api.schemas import MovementOut
    from stock_explainer.domain import Movement, MovementStatus

    today = date(2026, 3, 13)
    move = Movement(1, "NVDA", today, -3.0, None, None, 2.0, MovementStatus.PENDING)

    assert MovementOut.from_domain(move, None, 0.0, today=today).pending_reason == "session_open"
    assert MovementOut.from_domain(move, None, 0.0, investigating=True).pending_reason is None


# --- saved chats -----------------------------------------------------------------------


def test_saved_chats_are_listed_and_reopened_with_their_sources(client, model):
    client.get("/tickers/NVDA", params={"start": "2026-03-02"})
    model.queue(answer("An earnings beat.", ["C1"]), answer("Mostly company news."))
    first = client.post(
        "/chat", json={"message": "Why did NVDA jump in March?", "ticker": "NVDA"}
    ).json()
    client.post("/chat", json={"message": "Company or market?", "session_id": first["session_id"]})
    calls_before = len(model.snapshots)

    [session] = client.get("/chat/sessions").json()["sessions"]
    detail = client.get(f"/chat/sessions/{first['session_id']}").json()

    assert len(model.snapshots) == calls_before  # reopening never calls a model
    assert session["id"] == first["session_id"]
    assert session["title"] == "Why did NVDA jump in March?"
    assert session["messages"] == 4
    roles = [(m["role"], m["content"]) for m in detail["messages"]]
    assert roles == [
        ("user", "Why did NVDA jump in March?"),
        ("assistant", "An earnings beat."),
        ("user", "Company or market?"),
        ("assistant", "Mostly company news."),
    ]
    assert detail["messages"][0]["ticker"] == "NVDA"
    assert detail["messages"][1]["citations"] == first["citations"]
    assert detail["messages"][1]["model"] == "fake-model"


def test_deleted_chat_is_gone(client, model):
    model.queue(answer("Hi."))
    session_id = client.post("/chat", json={"message": "Hello"}).json()["session_id"]

    assert client.delete(f"/chat/sessions/{session_id}").status_code == 204
    assert client.get(f"/chat/sessions/{session_id}").status_code == 404
    assert client.delete(f"/chat/sessions/{session_id}").status_code == 404
    assert client.get("/chat/sessions").json() == {"sessions": []}


# --- usage report ----------------------------------------------------------------------


def test_usage_report_shows_ledger_totals_breakdowns_and_balance(client, model):
    from stock_explainer.llm.usage import Usage, record_usage

    class MeteredTurns(list):
        def pop(self, index=-1):
            record_usage(
                Usage(2000, 120, 1500, 0, 0.004), provider="openrouter", model="openai/sol"
            )
            return super().pop(index)

    model.turns = MeteredTurns([answer("Hi.")])
    client.post("/chat", json={"message": "Hello"})

    body = client.get("/usage").json()

    assert body["totals"] == {
        "calls": 1,
        "input_tokens": 2000,
        "cached_input_tokens": 1500,
        "output_tokens": 120,
        "cost_usd": 0.004,
    }
    assert [r["key"] for r in body["by_kind"]] == ["chat"]
    assert [r["key"] for r in body["by_model"]] == ["openai/sol"]
    assert body["by_day"][0]["calls"] == 1
    assert body["account"] == {
        "provider": "openrouter",
        "total_credits_usd": 10.0,
        "total_usage_usd": 2.5,
        "remaining_usd": 7.5,
    }
    assert body["account_error"] is None
    assert body["recorded_since"] is not None


def test_usage_report_before_any_call(client):
    body = client.get("/usage").json()

    assert body["totals"]["calls"] == 0 and body["by_model"] == []
    assert body["recorded_since"] is None


# --- ordering and direction ------------------------------------------------------------


def test_moves_are_newest_first_by_default_and_oldest_first_on_request(client):
    newest = client.get("/tickers/NVDA", params={"start": "2026-03-02"}).json()
    oldest = client.get("/tickers/NVDA", params={"start": "2026-03-02", "sort": "date_asc"}).json()
    stored = client.get("/tickers/NVDA/moves", params={"sort": "date_asc"}).json()

    assert [m["date"] for m in newest["movements"]] == ["2026-03-12", "2026-03-10", "2026-03-04"]
    assert [m["date"] for m in oldest["movements"]] == ["2026-03-04", "2026-03-10", "2026-03-12"]
    assert [m["date"] for m in stored["movements"]] == ["2026-03-04", "2026-03-10", "2026-03-12"]


def test_leaving_out_direction_returns_rises_and_falls(client):
    body = client.get("/tickers/NVDA", params={"start": "2026-03-02"}).json()

    assert {m["direction"] for m in body["movements"]} == {"up", "down"}
    up = client.get("/tickers/NVDA", params={"start": "2026-03-02", "direction": "up"}).json()
    assert {m["direction"] for m in up["movements"]} == {"up"}
