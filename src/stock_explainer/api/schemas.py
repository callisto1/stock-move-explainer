"""Response models. Every field is always present (empty lists and nulls rather than missing
keys) so clients get the same shape on every call."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from stock_explainer.domain import (
    Category,
    Direction,
    Movement,
    MovementStatus,
    PrimaryDriver,
    RankedEvidence,
    SourceType,
    TickerSummary,
    UsageTotals,
)
from stock_explainer.llm.usage import Usage
from stock_explainer.reports import TickerReport
from stock_explainer.usage_report import UsageReport


class EvidenceSourceOut(BaseModel):
    type: SourceType
    name: str
    title: str
    uri: str
    published_at: str | None
    excerpt: str | None


class EvidenceOut(BaseModel):
    rank: int = Field(description="1 is the most relevant.")
    relevance_score: float = Field(ge=0, le=1)
    category: Category
    rationale: str
    source: EvidenceSourceOut

    @classmethod
    def from_domain(cls, ranked: RankedEvidence) -> "EvidenceOut":
        item = ranked.item
        return cls(
            rank=ranked.rank,
            relevance_score=ranked.relevance_score,
            category=ranked.category,
            rationale=ranked.rationale,
            source=EvidenceSourceOut(
                type=item.source_type,
                name=item.source_name,
                title=item.title,
                uri=item.uri,
                published_at=item.published_at,
                excerpt=item.excerpt,
            ),
        )


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = Field(description="Input tokens read from the prompt cache.")
    cost_usd: float | None = Field(description="None when the provider does not report cost.")

    @classmethod
    def from_domain(cls, usage: Usage | None) -> "UsageOut | None":
        if usage is None:
            return None
        return cls(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cost_usd=usage.cost_usd,
        )


class ExplanationOut(BaseModel):
    summary: str
    primary_driver: PrimaryDriver
    sources_consulted: list[str]
    evidence: list[EvidenceOut]
    usage: UsageOut | None = Field(description="Model usage of the investigation.")


class MovementOut(BaseModel):
    date: date
    pct_change: float
    direction: Direction
    market_pct_change: float | None
    sector_pct_change: float | None
    status: MovementStatus
    explanation: ExplanationOut | None
    error: str | None
    failed_attempts: int
    total_cost_usd: float = Field(description="All attempts, failed ones and refreshes included.")
    investigating: bool = Field(description="An investigation of this move is running now.")
    pending_reason: Literal["not_started", "session_open"] | None = Field(
        description="Why a pending move has no explanation: not investigated yet "
        "(over the per-request cap), or today's move while the session may be open."
    )

    @classmethod
    def from_domain(
        cls,
        movement: Movement,
        category: Category | None,
        min_relevance: float,
        investigating: bool = False,
        today: date | None = None,
    ) -> "MovementOut":
        explanation = None
        if movement.explanation is not None:
            evidence = [
                EvidenceOut.from_domain(e)
                for e in movement.explanation.evidence
                if (category is None or e.category is category)
                and e.relevance_score >= min_relevance
            ]
            explanation = ExplanationOut(
                summary=movement.explanation.summary,
                primary_driver=movement.explanation.primary_driver,
                sources_consulted=movement.explanation.sources_consulted,
                evidence=evidence,
                usage=UsageOut.from_domain(movement.explanation.usage),
            )
        return cls(
            date=movement.date,
            pct_change=round(movement.pct_change, 3),
            direction=movement.direction,
            market_pct_change=_round(movement.market_pct_change),
            sector_pct_change=_round(movement.sector_pct_change),
            status=movement.status,
            explanation=explanation,
            error=movement.error,
            failed_attempts=movement.failed_attempts,
            total_cost_usd=round(movement.total_cost_usd, 6),
            investigating=investigating,
            pending_reason=_pending_reason(movement, investigating, today),
        )


class PriceOut(BaseModel):
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int


class WindowOut(BaseModel):
    start: date
    end: date


class CountsOut(BaseModel):
    trading_days: int
    movements: int
    explained: int
    pending: int
    failed: int


class TickerReportOut(BaseModel):
    ticker: str
    company_name: str
    sector: str | None
    industry: str | None
    window: WindowOut
    threshold_pct: float
    counts: CountsOut
    total_cost_usd: float = Field(description="Model spend on the moves returned.")
    prices: list[PriceOut]
    movements: list[MovementOut]


def report_out(
    report: TickerReport,
    direction: Direction | None,
    driver: PrimaryDriver | None,
    category: Category | None,
    min_relevance: float,
    include_prices: bool,
    sort: Literal["date_desc", "date_asc"] = "date_desc",
) -> TickerReportOut:
    """Applies the filters. Move filters (direction, driver) select moves; evidence filters
    (category, min_relevance) trim each move's evidence and drop moves left with none, so
    `counts` always describe the moves returned."""
    evidence_filtered = category is not None or min_relevance > 0
    movements: list[MovementOut] = []
    ordered = sorted(report.movements, key=lambda m: m.date, reverse=sort == "date_desc")
    for movement in ordered:
        if direction is not None and movement.direction is not direction:
            continue
        if driver is not None and (
            movement.explanation is None or movement.explanation.primary_driver is not driver
        ):
            continue
        out = MovementOut.from_domain(
            movement,
            category,
            min_relevance,
            investigating=movement.id in report.investigating,
            today=report.today,
        )
        if evidence_filtered and (out.explanation is None or not out.explanation.evidence):
            continue
        movements.append(out)

    return TickerReportOut(
        ticker=report.company.ticker,
        company_name=report.company.name,
        sector=report.company.sector,
        industry=report.company.industry,
        window=WindowOut(start=report.start, end=report.end),
        threshold_pct=report.threshold_pct,
        counts=CountsOut(
            trading_days=len(report.prices),
            movements=len(movements),
            explained=sum(m.status is MovementStatus.EXPLAINED for m in movements),
            pending=sum(m.status is MovementStatus.PENDING for m in movements),
            failed=sum(m.status is MovementStatus.FAILED for m in movements),
        ),
        total_cost_usd=round(sum(m.total_cost_usd for m in movements), 6),
        prices=[
            PriceOut(
                date=b.date,
                open=round(b.open, 4),
                high=round(b.high, 4),
                low=round(b.low, 4),
                close=round(b.close, 4),
                volume=b.volume,
            )
            for b in report.prices
        ]
        if include_prices
        else [],
        movements=movements,
    )


class MoveCountsOut(BaseModel):
    movements: int
    explained: int
    pending: int
    failed: int
    investigating: int = Field(description="Being investigated now (pending or failed ones).")


class TickerSummaryOut(BaseModel):
    ticker: str
    company_name: str
    sector: str | None
    cached_from: date | None = Field(description="First day of cached prices.")
    cached_to: date | None = Field(description="Last settled day of cached prices.")
    counts: MoveCountsOut
    last_explained_at: str | None
    total_cost_usd: float

    @classmethod
    def from_domain(cls, summary: TickerSummary) -> "TickerSummaryOut":
        return cls(
            ticker=summary.ticker,
            company_name=summary.name,
            sector=summary.sector,
            cached_from=summary.cached_from,
            cached_to=summary.cached_to,
            counts=MoveCountsOut(
                movements=summary.movements,
                explained=summary.explained,
                pending=summary.pending,
                failed=summary.failed,
                investigating=summary.investigating,
            ),
            last_explained_at=summary.last_explained_at,
            total_cost_usd=round(summary.total_cost_usd, 6),
        )


class TickerListOut(BaseModel):
    tickers: list[TickerSummaryOut]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    ticker: str | None = Field(default=None, description="Optional ticker to focus on.")


class CitationOut(BaseModel):
    ticker: str
    date: date
    rank: int
    category: Category
    title: str
    uri: str
    source_type: SourceType


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[CitationOut]
    model: str
    usage: UsageOut | None


class ChatSessionOut(BaseModel):
    id: str
    title: str = Field(description="The chat's first question.")
    created_at: str
    updated_at: str
    messages: int


class ChatSessionListOut(BaseModel):
    sessions: list[ChatSessionOut]


class ChatMessageOut(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    ticker: str | None = Field(description="Ticker in focus when a question was asked.")
    citations: list[CitationOut]
    model: str | None
    usage: UsageOut | None
    created_at: str | None


class ChatSessionDetailOut(BaseModel):
    session_id: str
    messages: list[ChatMessageOut]


class UsageTotalsOut(BaseModel):
    calls: int
    input_tokens: int = Field(description="All prompt tokens, cached ones included.")
    cached_input_tokens: int = Field(description="Prompt tokens read from the provider's cache.")
    output_tokens: int = Field(description="Completion tokens, reasoning included.")
    cost_usd: float = Field(description="Sum of the cost the provider reported per call.")


class UsageRowOut(UsageTotalsOut):
    key: str


class AccountBalanceOut(BaseModel):
    provider: str
    total_credits_usd: float
    total_usage_usd: float
    remaining_usd: float


class UsageReportOut(BaseModel):
    recorded_since: str | None = Field(description="Time of the first call in the ledger.")
    totals: UsageTotalsOut
    by_kind: list[UsageRowOut] = Field(description="investigation or chat")
    by_model: list[UsageRowOut]
    by_ticker: list[UsageRowOut]
    by_day: list[UsageRowOut] = Field(description="Most recent day first (UTC).")
    account: AccountBalanceOut | None = Field(description="The provider account's credit.")
    account_error: str | None


def _usage_totals_out(totals: UsageTotals) -> dict:
    return {
        "calls": totals.calls,
        "input_tokens": totals.input_tokens,
        "cached_input_tokens": totals.cached_input_tokens,
        "output_tokens": totals.output_tokens,
        "cost_usd": round(totals.cost_usd, 6),
    }


def usage_report_out(report: UsageReport) -> UsageReportOut:
    summary = report.summary

    def rows(items: list[UsageTotals]) -> list[UsageRowOut]:
        return [UsageRowOut(key=i.key, **_usage_totals_out(i)) for i in items]

    balance = report.balance
    return UsageReportOut(
        recorded_since=summary.first_call_at,
        totals=UsageTotalsOut(**_usage_totals_out(summary.totals)),
        by_kind=rows(summary.by_kind),
        by_model=rows(summary.by_model),
        by_ticker=rows(summary.by_ticker),
        by_day=rows(summary.by_day),
        account=AccountBalanceOut(
            provider=balance.provider,
            total_credits_usd=round(balance.total_credits_usd, 6),
            total_usage_usd=round(balance.total_usage_usd, 6),
            remaining_usd=round(balance.remaining_usd, 6),
        )
        if balance
        else None,
        account_error=report.balance_error,
    )


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


def _pending_reason(
    movement: Movement, investigating: bool, today: date | None
) -> Literal["not_started", "session_open"] | None:
    if movement.status is not MovementStatus.PENDING or investigating:
        return None
    if today is not None and movement.date >= today:
        return "session_open"
    return "not_started"


def _round(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None
