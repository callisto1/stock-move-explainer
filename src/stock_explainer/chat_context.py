"""Retrieval for chat: picks the stored moves and evidence relevant to a question, in code,
and formats them as context for a single model call. No model is involved here."""

import re
from dataclasses import dataclass, field
from datetime import date

from stock_explainer.config import Settings
from stock_explainer.domain import Movement, MovementStatus, RankedEvidence, TickerSummary
from stock_explainer.storage import Repository

MAX_TICKERS = 3
MAX_MOVES_PER_TICKER = 25
MAX_SEARCH_HITS = 10
EVIDENCE_PER_MOVE = 3
MAX_LISTED_TICKERS = 40
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9.\-]*")


@dataclass(frozen=True)
class ContextEvidence:
    ticker: str
    date: date
    item: RankedEvidence


@dataclass
class ChatContext:
    text: str
    tickers: list[str]
    refs: dict[str, ContextEvidence] = field(default_factory=dict)


def mentioned_tickers(text: str, stored: list[TickerSummary]) -> list[str]:
    """Stored tickers named in the text, by symbol or by the first word of the company name.
    Short symbols only count when written in capitals, so words like "on" or "it" do not
    match the tickers ON or IT."""
    found: list[str] = []
    lowered = text.lower()
    words = set(_WORD.findall(text))
    for summary in stored:
        symbol = summary.ticker
        by_symbol = symbol in words or (
            len(symbol) >= 3 and symbol.lower() in {w.lower() for w in words}
        )
        name_word = _significant_name_word(summary.name)
        by_name = name_word is not None and re.search(rf"\b{re.escape(name_word)}\b", lowered)
        if (by_symbol or by_name) and symbol not in found:
            found.append(symbol)
    return found


def _significant_name_word(name: str) -> str | None:
    words = [w for w in re.split(r"[\s,]+", name.lower()) if w not in {"the", "inc", "corp"}]
    return words[0] if words and len(words[0]) >= 4 else None


def build_chat_context(
    repository: Repository,
    settings: Settings,
    question: str,
    focus_ticker: str | None,
    previous_tickers: list[str],
    today: date,
) -> ChatContext:
    stored = repository.list_ticker_summaries(settings.move_threshold_pct)
    stored_symbols = {s.ticker for s in stored}

    tickers = [focus_ticker] if focus_ticker in stored_symbols else []
    tickers += [t for t in mentioned_tickers(question, stored) if t not in tickers]
    if not tickers:
        tickers = [t for t in previous_tickers if t in stored_symbols]
    tickers = tickers[:MAX_TICKERS]

    context = ChatContext(text="", tickers=tickers)
    sections = [_stored_tickers_section(stored)]
    by_symbol = {s.ticker: s for s in stored}
    for ticker in tickers:
        sections.append(_ticker_section(repository, settings, by_symbol[ticker], today, context))
    if not tickers:
        hits = repository.search_movements(question, limit=MAX_SEARCH_HITS)
        sections.append(_search_section(hits, context))
    context.text = "\n\n".join(sections)
    return context


def _stored_tickers_section(stored: list[TickerSummary]) -> str:
    if not stored:
        return "Stored tickers: none yet. The user can fetch a ticker in the UI."
    lines = ["Stored tickers (only these have data):"]
    for s in stored[:MAX_LISTED_TICKERS]:
        lines.append(
            f"- {s.ticker} ({s.name}): prices {s.cached_from} to {s.cached_to}, "
            f"{s.movements} moves, {s.explained} explained, {s.pending} pending, "
            f"{s.failed} failed"
        )
    return "\n".join(lines)


def _ticker_section(
    repository: Repository,
    settings: Settings,
    summary: TickerSummary,
    today: date,
    context: ChatContext,
) -> str:
    lines = [f"## {summary.ticker}: {summary.name} ({summary.sector or 'sector unknown'})"]
    if summary.cached_from and summary.cached_to:
        prices = repository.get_prices(summary.ticker, summary.cached_from, summary.cached_to)
        if len(prices) >= 2:
            first, last = prices[0], prices[-1]
            high = max(prices, key=lambda b: b.close)
            low = min(prices, key=lambda b: b.close)
            change = (last.close / first.close - 1) * 100
            lines.append(
                f"Closing prices {first.date} to {last.date}: {first.close:.2f} -> "
                f"{last.close:.2f} ({change:+.1f}%); high {high.close:.2f} on {high.date}, "
                f"low {low.close:.2f} on {low.date}."
            )
    movements = repository.list_movements(
        summary.ticker, date(1900, 1, 1), today, settings.move_threshold_pct
    )
    movements.sort(key=lambda m: m.date, reverse=True)
    if not movements:
        lines.append("No moves of the threshold size are stored.")
    else:
        lines.append(f"Moves of {settings.move_threshold_pct}% or more, newest first:")
        for movement in movements[:MAX_MOVES_PER_TICKER]:
            lines.extend(_movement_lines(movement, context))
    return "\n".join(lines)


def _search_section(hits: list[Movement], context: ChatContext) -> str:
    if not hits:
        return "No stored move matches the question's words."
    lines = ["## Stored moves matching the question, best match first"]
    for movement in hits:
        lines.extend(_movement_lines(movement, context, with_ticker=True))
    return "\n".join(lines)


def _movement_lines(
    movement: Movement, context: ChatContext, with_ticker: bool = False
) -> list[str]:
    prefix = f"{movement.ticker} " if with_ticker else ""
    market = (
        f", S&P 500 {movement.market_pct_change:+.2f}%"
        if movement.market_pct_change is not None
        else ""
    )
    sector = (
        f", sector {movement.sector_pct_change:+.2f}%"
        if movement.sector_pct_change is not None
        else ""
    )
    head = f"- {prefix}{movement.date}: {movement.pct_change:+.2f}%{market}{sector}."
    if movement.explanation is None:
        state = "failed" if movement.status is MovementStatus.FAILED else "pending"
        return [f"{head} Not explained yet ({state})."]

    explanation = movement.explanation
    lines = [f"{head} Driver: {explanation.primary_driver.value}. {explanation.summary}"]
    for ranked in explanation.evidence[:EVIDENCE_PER_MOVE]:
        ref = f"C{len(context.refs) + 1}"
        context.refs[ref] = ContextEvidence(movement.ticker, movement.date, ranked)
        item = ranked.item
        lines.append(
            f"  [{ref}] {item.title} ({item.source_type.value}, {ranked.category.value}, "
            f"relevance {ranked.relevance_score:.2f}"
            f"{', ' + item.published_at if item.published_at else ''}): {ranked.rationale}"
        )
    return lines
