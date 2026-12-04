"""Chat over the stored findings. The model answers from the database through read-only
tools, and can run an analysis for a ticker or window that has not been analysed yet."""

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from stock_explainer.config import Settings
from stock_explainer.domain import Category, Movement, SourceType
from stock_explainer.llm import (
    ModelError,
    ModelProvider,
    StopReason,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from stock_explainer.llm.usage import Usage, metering
from stock_explainer.prices import market_today
from stock_explainer.reports import ReportService
from stock_explainer.storage import Repository
from stock_explainer.tickers import normalize_ticker

logger = logging.getLogger(__name__)

MAX_CHAT_TURNS = 8
# Earlier messages replayed to the model; older ones are dropped to bound prompt size.
MAX_HISTORY_MESSAGES = 20
TODAY_PLACEHOLDER = "{today}"

SYSTEM_PROMPT = """\
You answer questions about why stocks moved, using a database of detected large daily moves \
and the ranked evidence behind each explanation.

- Use the tools to look things up. Never invent moves, dates, numbers or sources.
- If a ticker or period has not been analysed yet, call analyze_ticker first. It is slow \
and costs money, so only use it when the stored data cannot answer the question.
- Give your final answer by calling submit_answer. Cite the evidence you relied on: each \
citation is the ticker, the move date and the evidence URI exactly as the tools returned them.
- Keep answers short and plain. Say clearly when the evidence is thin or a move is unexplained.
- Today's date is {today}."""


def _tool(name: str, description: str, properties: dict[str, Any]) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    )


_TICKER = {"type": "string", "description": "Ticker symbol, e.g. NVDA."}
_DATE = {"type": "string", "description": "YYYY-MM-DD"}

SUBMIT_ANSWER_TOOL = _tool(
    "submit_answer",
    "Give your final answer to the user. Call this once, when you are done.",
    {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ticker": _TICKER,
                    "date": _DATE,
                    "evidence_uri": {"type": "string"},
                },
                "required": ["ticker", "date", "evidence_uri"],
                "additionalProperties": False,
            },
        },
    },
)

CHAT_TOOLS = [
    _tool(
        "list_movements",
        "List stored large moves for a ticker in a date range, with their summaries.",
        {"ticker": _TICKER, "start_date": _DATE, "end_date": _DATE},
    ),
    _tool(
        "get_movement",
        "Get one stored move with its full ranked evidence.",
        {"ticker": _TICKER, "date": _DATE},
    ),
    _tool(
        "get_prices",
        "Get stored daily closing prices for a ticker in a date range.",
        {"ticker": _TICKER, "start_date": _DATE, "end_date": _DATE},
    ),
    _tool(
        "analyze_ticker",
        "Fetch prices and explain large moves for a ticker over the last N days, storing "
        "the results. Slow: use only when stored data is missing.",
        {"ticker": _TICKER, "lookback_days": {"type": "integer", "description": "1 to 365."}},
    ),
    SUBMIT_ANSWER_TOOL,
]


class ChatError(Exception):
    pass


class ChatSessionNotFoundError(Exception):
    pass


@dataclass(frozen=True)
class Citation:
    ticker: str
    date: date
    rank: int
    category: Category
    title: str
    uri: str
    source_type: SourceType


@dataclass(frozen=True)
class ChatAnswer:
    session_id: str
    answer: str
    citations: list[Citation]
    model: str
    usage: Usage | None


class ChatService:
    def __init__(
        self,
        settings: Settings,
        provider: ModelProvider,
        repository: Repository,
        reports: ReportService,
        today=market_today,
    ):
        self._settings = settings
        self._provider = provider
        self._repository = repository
        self._reports = reports
        self._today = today

    @property
    def model_name(self) -> str:
        return self._provider.model

    def ask(self, message: str, session_id: str | None, ticker: str | None) -> ChatAnswer:
        history: list[tuple[str, str]] = []
        if session_id is not None:
            if not self._repository.chat_session_exists(session_id):
                raise ChatSessionNotFoundError(session_id)
            stored = self._repository.get_chat_messages(session_id)[-MAX_HISTORY_MESSAGES:]
            history = [(m["role"], m["content"]) for m in stored]
            while history and history[0][0] != "user":
                history = history[1:]  # replayed history must start with a user turn

        user_text = (
            message if not ticker else f"[Ticker in focus: {normalize_ticker(ticker)}]\n{message}"
        )
        with metering() as meter:
            try:
                raw_answer = self._run([*history, ("user", user_text)])
            except ModelError as error:
                raise ChatError(str(error)) from error
        answer = str(raw_answer.get("answer") or "").strip()
        if not answer:
            raise ChatError("The model returned an empty answer")
        citations = self._resolve_citations(raw_answer.get("citations") or [])

        # Sessions and history are written only after a successful turn. Only the question
        # and the final answer are kept; tool calls within a turn are not needed later.
        if session_id is None:
            session_id = uuid.uuid4().hex
            self._repository.create_chat_session(session_id)
        self._repository.append_chat_messages(
            session_id,
            [{"role": "user", "content": user_text}, {"role": "assistant", "content": answer}],
        )
        usage = meter.total if meter.total.calls else None
        return ChatAnswer(session_id, answer, citations, self._provider.model, usage)

    def _run(self, messages: list[tuple[str, str]]) -> dict[str, Any]:
        system = SYSTEM_PROMPT.replace(TODAY_PLACEHOLDER, self._today().isoformat())
        conversation = self._provider.start(system=system, messages=messages, tools=CHAT_TOOLS)
        for _ in range(MAX_CHAT_TURNS):
            turn = conversation.step()
            if turn.stop is StopReason.REFUSAL:
                raise ChatError("The model declined to answer")
            submission = next(
                (c for c in turn.tool_calls if c.name == SUBMIT_ANSWER_TOOL.name), None
            )
            if submission is not None:
                return submission.arguments
            if turn.stop is StopReason.PAUSED:
                continue
            if not turn.tool_calls:
                # A plain-text reply is still an answer, just without citations.
                return {"answer": turn.text, "citations": []}
            conversation.add_tool_results([self._run_tool(call) for call in turn.tool_calls])
        raise ChatError(f"No answer within {MAX_CHAT_TURNS} turns")

    def _run_tool(self, call: ToolCall) -> ToolResult:
        try:
            result = self._dispatch(call.name, call.arguments)
        except Exception as error:
            logger.info("Chat tool %s failed: %s", call.name, error)
            return ToolResult(call.id, f"{type(error).__name__}: {error}", is_error=True)
        return ToolResult(call.id, json.dumps(result))

    def _dispatch(self, name: str, tool_input: dict[str, Any]) -> Any:
        if name == "list_movements":
            ticker = normalize_ticker(tool_input["ticker"])
            start, end = _date_range(tool_input)
            movements = self._repository.list_movements(
                ticker, start, end, self._settings.move_threshold_pct
            )
            return [_movement_summary(m) for m in movements]
        if name == "get_movement":
            ticker = normalize_ticker(tool_input["ticker"])
            movement = self._repository.get_movement(ticker, date.fromisoformat(tool_input["date"]))
            if movement is None:
                return {"found": False}
            return _movement_detail(movement)
        if name == "get_prices":
            ticker = normalize_ticker(tool_input["ticker"])
            start, end = _date_range(tool_input)
            return [
                {"date": b.date.isoformat(), "close": round(b.close, 2)}
                for b in self._repository.get_prices(ticker, start, end)
            ]
        if name == "analyze_ticker":
            ticker = normalize_ticker(tool_input["ticker"])
            lookback = int(tool_input["lookback_days"])
            if not 1 <= lookback <= 365:
                raise ValueError("lookback_days must be between 1 and 365")
            end = self._today()
            report = self._reports.build_report(ticker, end - timedelta(days=lookback), end)
            return {
                "ticker": ticker,
                "company": report.company.name,
                "threshold_pct": report.threshold_pct,
                "movements": [_movement_summary(m) for m in report.movements],
            }
        raise ValueError(f"Unknown tool '{name}'")

    def _resolve_citations(self, raw: list[dict[str, Any]]) -> list[Citation]:
        """Keeps only citations that point at evidence stored for that move."""
        citations: list[Citation] = []
        seen: set[tuple[str, date, str]] = set()
        for entry in raw:
            try:
                ticker = normalize_ticker(entry["ticker"])
                day = date.fromisoformat(entry["date"])
            except (KeyError, ValueError):
                continue
            uri = str(entry.get("evidence_uri", ""))
            if (ticker, day, uri) in seen:
                continue
            movement = self._repository.get_movement(ticker, day)
            if movement is None or movement.explanation is None:
                continue
            match = next((e for e in movement.explanation.evidence if e.item.uri == uri), None)
            if match is None:
                continue
            seen.add((ticker, day, uri))
            citations.append(
                Citation(
                    ticker=ticker,
                    date=day,
                    rank=match.rank,
                    category=match.category,
                    title=match.item.title,
                    uri=uri,
                    source_type=match.item.source_type,
                )
            )
        return citations


def _date_range(tool_input: dict[str, Any]) -> tuple[date, date]:
    start = date.fromisoformat(tool_input["start_date"])
    end = date.fromisoformat(tool_input["end_date"])
    if end < start:
        raise ValueError("end_date is before start_date")
    return start, end


def _movement_summary(movement: Movement) -> dict[str, Any]:
    return {
        "date": movement.date.isoformat(),
        "pct_change": round(movement.pct_change, 2),
        "market_pct_change": movement.market_pct_change,
        "status": movement.status.value,
        "primary_driver": movement.explanation.primary_driver.value
        if movement.explanation
        else None,
        "summary": movement.explanation.summary if movement.explanation else None,
    }


def _movement_detail(movement: Movement) -> dict[str, Any]:
    detail = _movement_summary(movement)
    detail["evidence"] = [
        {
            "rank": e.rank,
            "relevance_score": e.relevance_score,
            "category": e.category.value,
            "rationale": e.rationale,
            "type": e.item.source_type.value,
            "title": e.item.title,
            "uri": e.item.uri,
            "published_at": e.item.published_at,
            "excerpt": (e.item.excerpt or "")[:400] or None,
        }
        for e in (movement.explanation.evidence if movement.explanation else [])
    ]
    return detail
