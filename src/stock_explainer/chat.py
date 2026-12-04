"""Chat over the stored findings: retrieve in code, answer with one model call.

Retrieval (`chat_context.py`) picks the relevant stored moves and evidence from SQLite and
labels each evidence item C1, C2, ... The model answers once, citing those labels, and the
citations are mapped back to stored evidence here. Chat never runs investigations: if data
is missing, the answer says so and the user fetches the ticker explicitly.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import date

from stock_explainer.chat_context import ChatContext, build_chat_context, mentioned_tickers
from stock_explainer.config import Settings
from stock_explainer.domain import Category, ChatMessage, ChatSessionSummary, SourceType
from stock_explainer.llm import ModelError, ModelProvider, StopReason, ToolSpec
from stock_explainer.llm.usage import Usage, metering
from stock_explainer.prices import market_today
from stock_explainer.storage import FOCUS_PREFIX, Repository
from stock_explainer.tickers import normalize_ticker

logger = logging.getLogger(__name__)

# Earlier messages replayed to the model; older ones are dropped to bound prompt size.
MAX_HISTORY_MESSAGES = 20

SYSTEM_PROMPT = """\
You answer questions about why stocks moved. Each question comes with context retrieved \
from a database: stored tickers, their large daily moves, and the ranked evidence behind \
each explanation, labelled C1, C2, ...

- Answer only from the context. Do not invent moves, dates, numbers or sources. General \
market knowledge may explain a concept, but say when you are doing that.
- If the context lacks what is needed (a ticker that is not stored, a move that is not \
explained yet, a period outside the stored prices), say so plainly and suggest fetching \
the ticker in the app.
- Call submit_answer once with your answer and the labels of the evidence you relied on.
- Keep answers short and plain."""

SUBMIT_ANSWER_TOOL = ToolSpec(
    name="submit_answer",
    description="Give your answer to the user, citing evidence labels from the context.",
    parameters={
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "citation_ids": {
                "type": "array",
                "items": {"type": "string", "description": "An evidence label, e.g. C3."},
            },
        },
        "required": ["answer", "citation_ids"],
        "additionalProperties": False,
    },
)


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
        today=market_today,
    ):
        self._settings = settings
        self._provider = provider
        self._repository = repository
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
            history = [(m.role, m.content) for m in stored]
            while history and history[0][0] != "user":
                history = history[1:]  # replayed history must start with a user turn

        focus = normalize_ticker(ticker) if ticker else None
        user_text = f"{FOCUS_PREFIX}{focus}]\n{message}" if focus else message
        context = build_chat_context(
            self._repository,
            self._settings,
            message,
            focus,
            self._previous_tickers(history),
            self._today(),
        )
        prompt = (
            f"Context from the database:\n\n{context.text}\n\n"
            f"Today's date: {self._today().isoformat()}\n\nQuestion: {user_text}"
        )

        with metering() as meter:
            try:
                answer, citation_ids = self._answer([*history, ("user", prompt)])
            except ModelError as error:
                raise ChatError(str(error)) from error
            finally:
                # Calls are paid for whether or not they produced a usable answer.
                ledger_ticker = focus or (context.tickers[0] if context.tickers else None)
                self._repository.record_model_calls(meter.calls, kind="chat", ticker=ledger_ticker)
        citations = _resolve_citations(citation_ids, context)

        # Sessions and history are written only after a successful turn. Each turn keeps the
        # question, the answer and its citations and cost, so a reopened chat shows exactly
        # what was answered; the retrieved context is rebuilt for every new question.
        usage = meter.total if meter.total.calls else None
        if session_id is None:
            session_id = uuid.uuid4().hex
            self._repository.create_chat_session(session_id, title=message)
        self._repository.append_chat_turn(
            session_id,
            user_text,
            answer,
            [citation_to_dict(c) for c in citations],
            usage,
            self._provider.model,
        )
        return ChatAnswer(session_id, answer, citations, self._provider.model, usage)

    def list_sessions(self, limit: int = 50) -> list[ChatSessionSummary]:
        return self._repository.list_chat_sessions(limit)

    def get_session(self, session_id: str) -> list[ChatMessage]:
        if not self._repository.chat_session_exists(session_id):
            raise ChatSessionNotFoundError(session_id)
        return self._repository.get_chat_messages(session_id)

    def delete_session(self, session_id: str) -> None:
        if not self._repository.delete_chat_session(session_id):
            raise ChatSessionNotFoundError(session_id)

    def _answer(self, messages: list[tuple[str, str]]) -> tuple[str, list[str]]:
        """Exactly one model call."""
        conversation = self._provider.start(
            system=SYSTEM_PROMPT, messages=messages, tools=[SUBMIT_ANSWER_TOOL]
        )
        turn = conversation.step()
        if turn.stop is StopReason.REFUSAL:
            raise ChatError("The model declined to answer")
        submission = next((c for c in turn.tool_calls if c.name == SUBMIT_ANSWER_TOOL.name), None)
        if submission is not None and isinstance(submission.arguments, dict):
            answer = str(submission.arguments.get("answer") or "").strip()
            raw_ids = submission.arguments.get("citation_ids") or []
            ids = [str(i).strip().upper() for i in raw_ids if isinstance(i, str)]
        else:
            answer, ids = turn.text.strip(), []  # a plain-text reply is still an answer
        if not answer:
            raise ChatError("The model returned an empty answer")
        return answer, ids

    def _previous_tickers(self, history: list[tuple[str, str]]) -> list[str]:
        """Tickers from the last question, so a follow-up like "was that company news?"
        keeps its subject."""
        last_question = next((text for role, text in reversed(history) if role == "user"), "")
        stored = self._repository.list_ticker_summaries(self._settings.move_threshold_pct)
        return mentioned_tickers(last_question, stored)


def citation_to_dict(citation: Citation) -> dict:
    return {
        "ticker": citation.ticker,
        "date": citation.date.isoformat(),
        "rank": citation.rank,
        "category": citation.category.value,
        "title": citation.title,
        "uri": citation.uri,
        "source_type": citation.source_type.value,
    }


def split_focus(question: str) -> tuple[str | None, str]:
    """Separates the focus marker stored with a question from the question itself."""
    if question.startswith(FOCUS_PREFIX) and "]\n" in question:
        marker, text = question.split("]\n", 1)
        return marker.removeprefix(FOCUS_PREFIX), text
    return None, question


def _resolve_citations(citation_ids: list[str], context: ChatContext) -> list[Citation]:
    citations: list[Citation] = []
    for ref in dict.fromkeys(citation_ids):  # dedupe, keep order
        entry = context.refs.get(ref)
        if entry is None:
            logger.info("Dropping unknown citation %r", ref)
            continue
        ranked = entry.item
        citations.append(
            Citation(
                ticker=entry.ticker,
                date=entry.date,
                rank=ranked.rank,
                category=ranked.category,
                title=ranked.item.title,
                uri=ranked.item.uri,
                source_type=ranked.item.source_type,
            )
        )
    return citations
