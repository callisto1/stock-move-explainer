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
)
from stock_explainer.reports import TickerReport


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


class ExplanationOut(BaseModel):
    summary: str
    primary_driver: PrimaryDriver
    sources_consulted: list[str]
    evidence: list[EvidenceOut]


class MovementOut(BaseModel):
    date: date
    pct_change: float
    direction: Direction
    market_pct_change: float | None
    sector_pct_change: float | None
    status: MovementStatus
    explanation: ExplanationOut | None
    error: str | None

    @classmethod
    def from_domain(
        cls, movement: Movement, category: Category | None, min_relevance: float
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
    prices: list[PriceOut]
    movements: list[MovementOut]


def report_out(
    report: TickerReport,
    direction: Literal["up", "down", "all"],
    driver: PrimaryDriver | None,
    category: Category | None,
    min_relevance: float,
    include_prices: bool,
) -> TickerReportOut:
    movements = [
        m
        for m in report.movements
        if (direction == "all" or m.direction.value == direction)
        and (
            driver is None or (m.explanation is not None and m.explanation.primary_driver is driver)
        )
    ]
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
        movements=[MovementOut.from_domain(m, category, min_relevance) for m in movements],
    )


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


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


def _round(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None
