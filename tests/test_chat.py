"""Chat answers from stored data with one model call: retrieval happens in code."""

from datetime import date

import pytest

from stock_explainer.chat import ChatError, ChatService
from stock_explainer.chat_context import build_chat_context
from stock_explainer.config import Settings
from stock_explainer.domain import (
    Category,
    CompanyProfile,
    DetectedMove,
    EvidenceItem,
    Explanation,
    PriceBar,
    PrimaryDriver,
    RankedEvidence,
    SourceType,
)
from stock_explainer.llm import AssistantTurn, StopReason, ToolCall
from stock_explainer.storage import Repository
from tests.fakes import FakeProvider

TODAY = date(2026, 12, 4)


@pytest.fixture
def repo(tmp_path):
    repo = Repository(tmp_path / "chat.db")
    repo.upsert_company(CompanyProfile("NVDA", "NVIDIA Corporation", "Technology", "Semis"))
    repo.upsert_company(CompanyProfile("KO", "The Coca-Cola Company", "Consumer Defensive", None))
    repo.set_coverage("NVDA", date(2026, 11, 1), date(2026, 12, 3))
    repo.upsert_prices(
        "NVDA",
        [
            PriceBar(date(2026, 11, 2), 1, 1, 1, 200.0, 1),
            PriceBar(date(2026, 12, 3), 1, 1, 1, 150.0, 1),
        ],
    )
    explain(
        repo,
        "NVDA",
        date(2026, 11, 20),
        -14.0,
        "An SEC probe into accounting hit the stock.",
        "SEC probe reportedly investigates Nvidia accounting",
        "https://news/sec",
    )
    explain(
        repo,
        "NVDA",
        date(2026, 11, 5),
        -9.3,
        "A broad AI selloff after the midterms.",
        "Democrats' win spooks AI investors",
        "https://news/midterms",
        Category.MACRO,
    )
    repo.upsert_movement("NVDA", DetectedMove(date(2026, 12, 2), 100, 97, -3.0), None, None, 2.0)
    explain(
        repo,
        "KO",
        date(2026, 10, 21),
        3.1,
        "Coca-Cola beat earnings estimates.",
        "Coca-Cola tops estimates",
        "https://news/ko",
    )
    return repo


def explain(repo, ticker, day, pct, summary, title, uri, category=Category.COMPANY):
    movement_id = repo.upsert_movement(
        ticker, DetectedMove(day, 100.0, 100 + pct, pct), -1.0, -2.0, 2.0
    )
    item = EvidenceItem(SourceType.NEWS, "exa", uri, title, day.isoformat(), "excerpt")
    repo.save_explanation(
        movement_id,
        Explanation(
            summary,
            PrimaryDriver(category.value),
            [RankedEvidence(1, 0.9, category, "Direct cause.", item)],
            ["exa"],
        ),
    )


def context(repo, question, focus=None, previous=()):
    return build_chat_context(repo, Settings(), question, focus, list(previous), TODAY)


# --- retrieval -------------------------------------------------------------------------


def test_focused_ticker_brings_its_moves_evidence_and_price_summary(repo):
    ctx = context(repo, "Why has it been dipping recently?", focus="NVDA")

    assert ctx.tickers == ["NVDA"]
    assert "2026-11-20" in ctx.text and "SEC probe" in ctx.text
    assert "200.00" in ctx.text and "150.00" in ctx.text and "-25.0%" in ctx.text
    assert "2026-12-02" in ctx.text and "not explained yet" in ctx.text.lower()
    assert ctx.text.index("2026-11-20") < ctx.text.index("2026-11-05")  # newest first
    ref = next(r for r, e in ctx.refs.items() if e.item.item.uri == "https://news/sec")
    assert f"[{ref}]" in ctx.text


@pytest.mark.parametrize("question", ["why did NVDA fall?", "what about nvda", "and Nvidia?"])
def test_tickers_mentioned_by_symbol_or_company_name_are_found(repo, question):
    assert context(repo, question).tickers == ["NVDA"]


def test_follow_up_without_a_ticker_reuses_the_previous_tickers(repo):
    assert context(repo, "Was that company news?", previous=["KO"]).tickers == ["KO"]


def test_question_about_no_ticker_falls_back_to_full_text_search(repo):
    ctx = context(repo, "Which moves were caused by an SEC probe?")

    assert ctx.tickers == []
    assert "SEC probe" in ctx.text
    assert "Coca-Cola beat" not in ctx.text


def test_every_stored_ticker_is_listed_so_the_model_knows_what_exists(repo):
    ctx = context(repo, "What about AAPL?")

    assert "NVDA" in ctx.text and "KO" in ctx.text
    assert ctx.tickers == []


# --- one model call ----------------------------------------------------------------------


def chat_service(repo, provider):
    return ChatService(Settings(), provider, repo, today=lambda: TODAY)


def submit(answer: str, ids=()) -> AssistantTurn:
    return AssistantTurn(
        StopReason.TOOL_USE,
        tool_calls=[ToolCall("a", "submit_answer", {"answer": answer, "citation_ids": list(ids)})],
    )


def test_a_question_is_answered_with_exactly_one_model_call_and_no_lookup_tools(repo):
    provider = FakeProvider()
    service = chat_service(repo, provider)
    ref = next(
        r
        for r, e in context(repo, "x", focus="NVDA").refs.items()
        if e.item.item.uri == "https://news/sec"
    )
    provider.queue(submit("An SEC probe.", [ref, "C999"]))

    answer = service.ask("Why did NVDA drop on Nov 20?", None, None)

    assert len(provider.snapshots) == 1
    assert [t.name for t in provider.conversations[0].tools] == ["submit_answer"]
    assert answer.answer == "An SEC probe."
    assert [(c.ticker, c.date, c.uri, c.rank) for c in answer.citations] == [
        ("NVDA", date(2026, 11, 20), "https://news/sec", 1)
    ]  # C999 is unknown and dropped
    role, prompt = provider.conversations[0].messages[0]
    assert role == "user" and "SEC probe" in prompt and "Why did NVDA drop" in prompt


def test_plain_text_reply_is_an_answer_without_citations(repo):
    provider = FakeProvider([AssistantTurn(StopReason.END, text="Here is what I found.")])

    answer = chat_service(repo, provider).ask("Hi", None, None)

    assert answer.answer == "Here is what I found." and answer.citations == []


def test_history_keeps_the_question_not_the_retrieved_context(repo):
    provider = FakeProvider([submit("First."), submit("Second.")])
    service = chat_service(repo, provider)
    first = service.ask("Tell me about NVDA", None, None)

    service.ask("Was it company news?", first.session_id, None)

    history = provider.conversations[1].messages
    assert history[:2] == [("user", "Tell me about NVDA"), ("assistant", "First.")]
    assert "SEC probe" in history[2][1]  # NVDA carried over from the previous question


@pytest.mark.parametrize(
    "turn",
    [
        AssistantTurn(StopReason.REFUSAL),
        AssistantTurn(StopReason.END, text=""),
        AssistantTurn(StopReason.TRUNCATED, text=""),
    ],
)
def test_unusable_replies_are_errors(repo, turn):
    with pytest.raises(ChatError):
        chat_service(repo, FakeProvider([turn])).ask("Hi", None, None)


def test_chat_calls_go_into_the_ledger_even_when_the_answer_fails(repo):
    from stock_explainer.llm.usage import Usage, record_usage

    class MeteredProvider(FakeProvider):
        def start(self, system, messages, tools, server_tools=None):
            conversation = super().start(system, messages, tools, server_tools)
            original = conversation.step

            def step():
                record_usage(Usage(900, 30, 0, 0, 0.002), provider="openrouter", model="openai/sol")
                return original()

            conversation.step = step
            return conversation

    provider = MeteredProvider([submit("An SEC probe."), AssistantTurn(StopReason.REFUSAL)])
    service = chat_service(repo, provider)
    service.ask("Why did NVDA drop?", None, "NVDA")
    with pytest.raises(ChatError):
        service.ask("And then?", None, None)

    summary = repo.usage_summary()
    assert [(r.key, r.calls) for r in summary.by_kind] == [("chat", 2)]
    assert [r.key for r in summary.by_model] == ["openai/sol"]
    assert [r.key for r in summary.by_ticker] == ["NVDA"]
