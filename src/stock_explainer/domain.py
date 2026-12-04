"""Core domain types shared by the price, signal, explainer and API layers."""

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import Any

from stock_explainer.llm.usage import Usage


class Direction(StrEnum):
    UP = "up"
    DOWN = "down"


class Category(StrEnum):
    """Why a piece of evidence is relevant to a move."""

    COMPANY = "company"
    INDUSTRY = "industry"
    MACRO = "macro"


class PrimaryDriver(StrEnum):
    COMPANY = "company"
    INDUSTRY = "industry"
    MACRO = "macro"
    UNCLEAR = "unclear"


class SourceType(StrEnum):
    """What kind of thing a piece of evidence is. New signal sources may add types."""

    NEWS = "news"
    MARKET_DATA = "market_data"
    DOCUMENT = "document"
    MODEL_ANALYSIS = "model_analysis"


class MovementStatus(StrEnum):
    EXPLAINED = "explained"
    PENDING = "pending"
    FAILED = "failed"


@dataclass(frozen=True)
class PriceBar:
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass(frozen=True)
class DetectedMove:
    date: date
    previous_close: float
    close: float
    pct_change: float

    @property
    def direction(self) -> Direction:
        return Direction.UP if self.pct_change > 0 else Direction.DOWN


@dataclass(frozen=True)
class CompanyProfile:
    ticker: str
    name: str
    sector: str | None
    industry: str | None


@dataclass(frozen=True)
class MoveContext:
    """Everything a signal source or the agent needs to know about one move."""

    company: CompanyProfile
    move: DetectedMove
    market_pct_change: float | None
    sector_etf: str | None
    sector_pct_change: float | None


@dataclass(frozen=True)
class EvidenceItem:
    """One piece of evidence from any signal source, before it is ranked."""

    source_type: SourceType
    source_name: str
    uri: str
    title: str
    published_at: str | None = None
    excerpt: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class RankedEvidence:
    rank: int
    relevance_score: float
    category: Category
    rationale: str
    item: EvidenceItem


@dataclass(frozen=True)
class Explanation:
    summary: str
    primary_driver: PrimaryDriver
    evidence: list[RankedEvidence]
    sources_consulted: list[str]
    usage: Usage | None = None  # model usage of the investigation that produced it


@dataclass(frozen=True)
class TickerSummary:
    """What is stored for one ticker: its cached price range and its moves by status."""

    ticker: str
    name: str
    sector: str | None
    cached_from: date | None
    cached_to: date | None
    movements: int
    explained: int
    pending: int
    failed: int
    last_explained_at: str | None
    total_cost_usd: float = 0.0
    investigating: int = 0  # moves being investigated right now (a subset of pending/failed)


@dataclass(frozen=True)
class UsageTotals:
    key: str | None
    calls: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_usd: float


@dataclass(frozen=True)
class UsageSummary:
    """Model usage recorded in the call ledger, overall and broken down."""

    totals: UsageTotals
    by_kind: list[UsageTotals]
    by_model: list[UsageTotals]
    by_ticker: list[UsageTotals]
    by_day: list[UsageTotals]
    first_call_at: str | None


@dataclass(frozen=True)
class ChatSessionSummary:
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: int


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "user" or "assistant"
    content: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage | None = None
    model: str | None = None
    created_at: str | None = None


@dataclass(frozen=True)
class Movement:
    """A stored move, with its explanation if one has been produced."""

    id: int
    ticker: str
    date: date
    pct_change: float
    market_pct_change: float | None
    sector_pct_change: float | None
    threshold_pct: float
    status: MovementStatus
    explanation: Explanation | None = None
    error: str | None = None
    failed_attempts: int = 0
    total_cost_usd: float = 0.0  # every attempt, failed ones and refreshes included

    @property
    def direction(self) -> Direction:
        return Direction.UP if self.pct_change > 0 else Direction.DOWN
