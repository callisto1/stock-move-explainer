"""HTTP API."""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from stock_explainer.api.schemas import (
    ChatMessageOut,
    ChatRequest,
    ChatResponse,
    ChatSessionDetailOut,
    ChatSessionListOut,
    ChatSessionOut,
    CitationOut,
    ErrorResponse,
    TickerListOut,
    TickerReportOut,
    TickerSummaryOut,
    UsageOut,
    UsageReportOut,
    report_out,
    usage_report_out,
)
from stock_explainer.chat import ChatError, ChatService, ChatSessionNotFoundError, split_focus
from stock_explainer.config import DEFAULT_MODELS, Settings
from stock_explainer.domain import Category, Direction, PrimaryDriver
from stock_explainer.explainer.agent import ExplainerAgent
from stock_explainer.llm import ModelProvider, build_provider
from stock_explainer.llm.openrouter import OpenRouterAccount
from stock_explainer.prices import (
    PriceService,
    TickerNotFoundError,
    YFinancePriceProvider,
    market_today,
)
from stock_explainer.reports import ReportService
from stock_explainer.signals.registry import build_signal_sources
from stock_explainer.storage import Repository
from stock_explainer.tickers import InvalidTickerError, normalize_ticker
from stock_explainer.usage_report import UsageService

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@dataclass(frozen=True)
class Services:
    settings: Settings
    reports: ReportService
    chat: ChatService
    usage: UsageService
    today: Callable[[], date] = market_today


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def build_services(settings: Settings) -> Services:
    repository = Repository(settings.database_path)
    prices = PriceService(repository, YFinancePriceProvider())

    def make_provider(kind: str | None = None, model: str | None = None) -> ModelProvider:
        kind = kind or settings.llm_provider
        if model is None:
            model = (
                settings.resolved_orchestrator_model
                if kind == settings.llm_provider
                else DEFAULT_MODELS[kind]
            )
        return build_provider(
            kind,
            model,
            settings.orchestrator_effort,
            openrouter_api_key=settings.openrouter_api_key,
            anthropic_api_key=settings.anthropic_api_key,
        )

    orchestrator = make_provider()
    explainer = ExplainerAgent(
        provider=orchestrator,
        max_turns=settings.max_agent_turns,
        sources=build_signal_sources(settings, make_provider),
    )
    reports = ReportService(settings, repository, prices, explainer)
    chat_provider = make_provider(settings.chat_provider, settings.resolved_chat_model)
    chat = ChatService(settings, chat_provider, repository)
    logger.info(
        "Orchestrator: %s via %s. Chat: %s via %s. Signal sources: %s",
        orchestrator.model,
        orchestrator.name,
        chat_provider.model,
        chat_provider.name,
        ", ".join(s.name for s in explainer.sources) or "none",
    )
    account = (
        OpenRouterAccount(settings.openrouter_api_key) if settings.openrouter_api_key else None
    )
    usage = UsageService(repository, account.balance if account else None)
    return Services(settings=settings, reports=reports, chat=chat, usage=usage)


def _error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content={"error": {"code": code, "message": message}}
    )


def create_app(services: Services | None = None) -> FastAPI:
    services = services or build_services(Settings())
    settings = services.settings
    today = services.today

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        # Queued background investigations are cancelled; running ones finish their call.
        services.reports.close()

    app = FastAPI(
        lifespan=lifespan,
        title="Stock Move Explainer",
        description="Explains large daily stock moves with ranked evidence from pluggable signals.",
        version="0.1.0",
        responses={
            400: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            502: {"model": ErrorResponse},
        },
    )

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, error: ApiError):
        return _error(error.status_code, error.code, error.message)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, error: RequestValidationError):
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'] if p not in ('query', 'body'))}: {e['msg']}"
            for e in error.errors()
        )
        return _error(422, "invalid_request", details)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, error: StarletteHTTPException):
        return _error(error.status_code, "http_error", str(error.detail))

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, error: Exception):
        logger.exception("Unhandled error")
        return _error(500, "internal_error", "Something went wrong on our side.")

    def resolve_window(
        lookback_days: int | None, start: date | None, end: date | None
    ) -> tuple[date, date]:
        if lookback_days is not None and start is not None:
            raise ApiError(422, "invalid_request", "Use either lookback_days or start, not both.")
        end = min(end or today(), today())
        if start is None:
            start = end - timedelta(days=lookback_days or settings.default_lookback_days)
        if start > end:
            raise ApiError(422, "invalid_request", "start must not be after end.")
        if (end - start).days > settings.max_lookback_days:
            raise ApiError(
                422,
                "invalid_request",
                f"The window may be at most {settings.max_lookback_days} days.",
            )
        return start, end

    def parse_ticker(raw: str) -> str:
        try:
            return normalize_ticker(raw)
        except InvalidTickerError as error:
            raise ApiError(400, "invalid_ticker", str(error)) from error

    def run_report(build, ticker: str, start: date, end: date):
        try:
            return build(ticker, start, end)
        except TickerNotFoundError as error:
            raise ApiError(404, "ticker_not_found", str(error)) from error

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/tickers", response_model=TickerListOut)
    def list_tickers() -> TickerListOut:
        """Tickers already fetched and stored, with their cached price range and move counts.
        Reads the database only; nothing is fetched or explained."""
        return TickerListOut(
            tickers=[TickerSummaryOut.from_domain(s) for s in services.reports.list_tickers()]
        )

    @app.get("/tickers/{ticker}/moves", response_model=TickerReportOut)
    def get_stored_moves(
        ticker: str,
        direction: Annotated[
            Direction | None,
            Query(description="Only rises (up) or only falls (down). Leave out for both."),
        ] = None,
        sort: Annotated[
            Literal["date_desc", "date_asc"], Query(description="Newest or oldest move first.")
        ] = "date_desc",
        driver: Annotated[PrimaryDriver | None, Query()] = None,
        category: Annotated[Category | None, Query()] = None,
        min_relevance: Annotated[float, Query(ge=0, le=1)] = 0.0,
    ) -> TickerReportOut:
        """Every stored move for a ticker with its explanation, from the database only.
        Never fetches prices or starts an investigation, so it is safe to poll."""
        symbol = parse_ticker(ticker)
        try:
            report = services.reports.stored_report(symbol)
        except TickerNotFoundError as error:
            raise ApiError(404, "ticker_not_found", f"{symbol} has not been fetched yet") from error
        return report_out(
            report, direction, driver, category, min_relevance, include_prices=False, sort=sort
        )

    @app.post("/tickers/{ticker}/investigate", response_model=TickerReportOut, status_code=202)
    def investigate_ticker(
        ticker: str,
        lookback_days: Annotated[int | None, Query(gt=0)] = None,
        start: date | None = None,
        end: date | None = None,
        force: Annotated[
            bool, Query(description="Also redo explained moves and exhausted failures.")
        ] = False,
    ) -> TickerReportOut:
        """Fetches prices and records the window's moves now, then investigates moves that
        need it in the background (largest first, at most MAX_MOVES_EXPLAINED). Returns at
        once; poll GET /tickers/{ticker}/moves to watch them fill in."""
        symbol = parse_ticker(ticker)
        window_start, window_end = resolve_window(lookback_days, start, end)
        report = run_report(
            lambda t, s, e: services.reports.start_investigation(t, s, e, force=force),
            symbol,
            window_start,
            window_end,
        )
        return report_out(report, None, None, None, 0.0, include_prices=False)

    @app.get("/usage", response_model=UsageReportOut)
    def usage_report() -> UsageReportOut:
        """Model calls recorded in the ledger (tokens and dollars, overall and by kind, model,
        ticker and day) and the OpenRouter account's balance, cached for a minute."""
        return usage_report_out(services.usage.report())

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/tickers/{ticker}", response_model=TickerReportOut)
    def get_ticker_report(
        ticker: str,
        lookback_days: Annotated[
            int | None, Query(gt=0, description="Days back from `end`. Default from settings.")
        ] = None,
        start: Annotated[
            date | None, Query(description="Window start (instead of lookback).")
        ] = None,
        end: Annotated[date | None, Query(description="Window end. Default today.")] = None,
        direction: Annotated[
            Direction | None,
            Query(description="Only rises (up) or only falls (down). Leave out for both."),
        ] = None,
        sort: Annotated[
            Literal["date_desc", "date_asc"], Query(description="Newest or oldest move first.")
        ] = "date_desc",
        driver: Annotated[
            PrimaryDriver | None, Query(description="Only moves with this primary driver.")
        ] = None,
        category: Annotated[
            Category | None, Query(description="Only evidence in this category.")
        ] = None,
        min_relevance: Annotated[float, Query(ge=0, le=1)] = 0.0,
        include_prices: bool = True,
    ) -> TickerReportOut:
        """Prices, large moves and their ranked explanations for a ticker. Moves without an
        explanation are explained on the way (largest first, capped per request) and cached."""
        symbol = parse_ticker(ticker)
        window_start, window_end = resolve_window(lookback_days, start, end)
        report = run_report(services.reports.build_report, symbol, window_start, window_end)
        return report_out(
            report, direction, driver, category, min_relevance, include_prices, sort=sort
        )

    @app.post("/tickers/{ticker}/refresh", response_model=TickerReportOut)
    def refresh_ticker_report(
        ticker: str,
        lookback_days: Annotated[int | None, Query(gt=0)] = None,
        start: date | None = None,
        end: date | None = None,
    ) -> TickerReportOut:
        """Re-explains moves in the window, replacing stored explanations."""
        symbol = parse_ticker(ticker)
        window_start, window_end = resolve_window(lookback_days, start, end)
        report = run_report(services.reports.refresh, symbol, window_start, window_end)
        return report_out(report, None, None, None, 0.0, include_prices=False)

    @app.get("/chat/sessions", response_model=ChatSessionListOut)
    def list_chat_sessions() -> ChatSessionListOut:
        """Saved chats, most recently active first."""
        return ChatSessionListOut(
            sessions=[
                ChatSessionOut(
                    id=s.id,
                    title=s.title,
                    created_at=s.created_at,
                    updated_at=s.updated_at,
                    messages=s.messages,
                )
                for s in services.chat.list_sessions()
            ]
        )

    @app.get("/chat/sessions/{session_id}", response_model=ChatSessionDetailOut)
    def get_chat_session(session_id: str) -> ChatSessionDetailOut:
        """A saved chat's messages, with each answer's citations and cost as they were
        when answered. Reads the database only; no model is called."""
        try:
            messages = services.chat.get_session(session_id)
        except ChatSessionNotFoundError as error:
            raise ApiError(404, "chat_session_not_found", f"Unknown session '{error}'") from error
        out = []
        for message in messages:
            ticker, content = (
                split_focus(message.content) if message.role == "user" else (None, message.content)
            )
            out.append(
                ChatMessageOut(
                    role=message.role,
                    content=content,
                    ticker=ticker,
                    citations=[CitationOut(**c) for c in message.citations],
                    model=message.model,
                    usage=UsageOut.from_domain(message.usage),
                    created_at=message.created_at,
                )
            )
        return ChatSessionDetailOut(session_id=session_id, messages=out)

    @app.delete("/chat/sessions/{session_id}", status_code=204)
    def delete_chat_session(session_id: str) -> Response:
        try:
            services.chat.delete_session(session_id)
        except ChatSessionNotFoundError as error:
            raise ApiError(404, "chat_session_not_found", f"Unknown session '{error}'") from error
        return Response(status_code=204)

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        """Ask questions about moves and their explanations. Pass back `session_id` to
        continue a conversation."""
        if request.ticker is not None:
            parse_ticker(request.ticker)
        try:
            answer = services.chat.ask(request.message, request.session_id, request.ticker)
        except ChatSessionNotFoundError as error:
            raise ApiError(404, "chat_session_not_found", f"Unknown session '{error}'") from error
        except ChatError as error:
            raise ApiError(502, "chat_failed", str(error)) from error
        return ChatResponse(
            session_id=answer.session_id,
            answer=answer.answer,
            citations=[
                CitationOut(
                    ticker=c.ticker,
                    date=c.date,
                    rank=c.rank,
                    category=c.category,
                    title=c.title,
                    uri=c.uri,
                    source_type=c.source_type,
                )
                for c in answer.citations
            ],
            model=answer.model,
            usage=UsageOut.from_domain(answer.usage),
        )

    app.state.services = services
    return app
