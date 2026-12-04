"""Builds a ticker report: prices, detected moves, and explanations (cached or new)."""

import logging
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
from typing import Protocol

from stock_explainer.config import Settings
from stock_explainer.domain import (
    CompanyProfile,
    DetectedMove,
    Explanation,
    MoveContext,
    Movement,
    MovementStatus,
    PriceBar,
    TickerSummary,
)
from stock_explainer.llm.usage import Usage, metering
from stock_explainer.movements import detect_moves
from stock_explainer.prices import (
    MARKET_BENCHMARK,
    PriceService,
    TickerNotFoundError,
    market_today,
    sector_etf_for,
)
from stock_explainer.storage import Repository

logger = logging.getLogger(__name__)


class MoveExplainer(Protocol):
    def explain(self, context: MoveContext) -> Explanation: ...


@dataclass(frozen=True)
class TickerReport:
    company: CompanyProfile
    start: date
    end: date
    threshold_pct: float
    prices: list[PriceBar]
    movements: list[Movement]
    # Ids of moves being investigated right now, and the market date, so clients can say
    # why a move has no explanation yet.
    investigating: frozenset[int] = frozenset()
    today: date | None = None


class ReportService:
    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        prices: PriceService,
        explainer: MoveExplainer,
        today: Callable[[], date] = market_today,
    ):
        self._settings = settings
        self._repository = repository
        self._prices = prices
        self._explainer = explainer
        self._today = today
        # Moves currently being explained by some request in this process: id -> ticker.
        self._in_flight: dict[int, str] = {}
        self._in_flight_lock = threading.Lock()
        # Long-lived pool for investigations started with start_investigation().
        self._background = ThreadPoolExecutor(
            max_workers=settings.explain_concurrency, thread_name_prefix="investigate"
        )
        self._pending_jobs: set[Future] = set()

    def list_tickers(self) -> list[TickerSummary]:
        """Tickers already stored, with move counts at the current threshold and how many
        of their moves are being investigated right now."""
        with self._in_flight_lock:
            running = list(self._in_flight.values())
        return [
            replace(summary, investigating=running.count(summary.ticker))
            for summary in self._repository.list_ticker_summaries(self._settings.move_threshold_pct)
        ]

    def build_report(self, ticker: str, start: date, end: date) -> TickerReport:
        """Report for the window, explaining moves that have no explanation yet, or whose
        earlier attempts failed fewer than `max_explain_attempts` times, up to the configured
        per-request limit."""
        return self._build(ticker, start, end, force=False)

    def refresh(self, ticker: str, start: date, end: date) -> TickerReport:
        """Like build_report, but re-explains every move in the window, whatever its status."""
        return self._build(ticker, start, end, force=True)

    def stored_report(self, ticker: str) -> TickerReport:
        """Everything stored for a ticker, from the database only: no price fetch, no
        investigation. Safe to call as often as a UI likes."""
        company = self._repository.get_company(ticker)
        if company is None:
            raise TickerNotFoundError(ticker)
        today = self._today()
        threshold = self._settings.move_threshold_pct
        movements = self._repository.list_movements(ticker, date(1900, 1, 1), today, threshold)
        coverage = self._repository.get_coverage(ticker)
        start = coverage[0] if coverage else min((m.date for m in movements), default=today)
        return TickerReport(
            company=company,
            start=start,
            end=today,
            threshold_pct=threshold,
            prices=[],
            movements=movements,
            investigating=self._in_flight_snapshot(),
            today=today,
        )

    def start_investigation(
        self, ticker: str, start: date, end: date, force: bool = False
    ) -> TickerReport:
        """Fetches prices and records moves now, then investigates the selected moves in the
        background and returns at once. Poll stored_report() to see them fill in."""
        company, bars, selected = self._prepare(ticker, start, end, force)
        claimed = self._try_claim(selected)
        previous_close = _previous_closes(bars)
        sector_etf = sector_etf_for(company.sector)
        for movement in claimed:
            context = _context(company, movement, previous_close, sector_etf)
            job = self._background.submit(self._run_claimed, movement, context)
            with self._in_flight_lock:
                self._pending_jobs.add(job)
            job.add_done_callback(self._forget_job)
        return self._report(company, start, end, bars)

    def wait_until_idle(self, timeout: float) -> bool:
        """Waits for background investigations to finish (for tests and shutdown)."""
        with self._in_flight_lock:
            jobs = list(self._pending_jobs)
        done, not_done = wait(jobs, timeout=timeout)
        return not not_done

    def close(self) -> None:
        """Stops accepting background work; queued investigations are cancelled."""
        self._background.shutdown(wait=False, cancel_futures=True)

    def _build(self, ticker: str, start: date, end: date, force: bool) -> TickerReport:
        company, bars, selected = self._prepare(ticker, start, end, force)
        with self._claim(selected) as claimed:
            self._explain(company, bars, claimed)
        return self._report(company, start, end, bars)

    def _prepare(
        self, ticker: str, start: date, end: date, force: bool
    ) -> tuple[CompanyProfile, list[PriceBar], list[Movement]]:
        """Fetches prices, records moves, and picks the moves to investigate."""
        company = self._prices.get_company(ticker)
        bars = self._prices.get_bars(ticker, start, end)
        threshold = self._settings.move_threshold_pct
        self._record_moves(company, bars, start, end, threshold)
        movements = self._repository.list_movements(ticker, start, end, threshold)
        # Today's move stays pending: the session may still be open, so the size of the
        # move (and the news behind it) can still change.
        today = self._today()
        selected = [m for m in movements if m.date < today and (force or self._needs_work(m))]
        selected.sort(key=lambda m: abs(m.pct_change), reverse=True)
        return company, bars, selected[: self._settings.max_moves_explained]

    def _report(
        self, company: CompanyProfile, start: date, end: date, bars: list[PriceBar]
    ) -> TickerReport:
        threshold = self._settings.move_threshold_pct
        return TickerReport(
            company=company,
            start=start,
            end=end,
            threshold_pct=threshold,
            prices=[b for b in bars if b.date >= start],
            movements=self._repository.list_movements(company.ticker, start, end, threshold),
            investigating=self._in_flight_snapshot(),
            today=self._today(),
        )

    def _run_claimed(self, movement: Movement, context: MoveContext) -> None:
        try:
            self._explain_one(movement, context)
        finally:
            with self._in_flight_lock:
                self._in_flight.pop(movement.id, None)

    def _forget_job(self, job: Future) -> None:
        with self._in_flight_lock:
            self._pending_jobs.discard(job)

    def _in_flight_snapshot(self) -> frozenset[int]:
        with self._in_flight_lock:
            return frozenset(self._in_flight)  # the ids

    def _try_claim(self, movements: list[Movement]) -> list[Movement]:
        with self._in_flight_lock:
            claimed = [m for m in movements if m.id not in self._in_flight]
            self._in_flight.update({m.id: m.ticker for m in claimed})
        return claimed

    def _needs_work(self, movement: Movement) -> bool:
        if movement.status is MovementStatus.PENDING:
            return True
        return (
            movement.status is MovementStatus.FAILED
            and movement.failed_attempts < self._settings.max_explain_attempts
        )

    @contextmanager
    def _claim(self, movements: list[Movement]) -> Iterator[list[Movement]]:
        """Reserves moves for this request. Moves another request is already explaining
        are skipped (they show as pending here), so no move is paid for twice."""
        claimed = self._try_claim(movements)
        try:
            yield claimed
        finally:
            with self._in_flight_lock:
                for movement in claimed:
                    self._in_flight.pop(movement.id, None)

    def _record_moves(
        self,
        company: CompanyProfile,
        bars: list[PriceBar],
        start: date,
        end: date,
        threshold: float,
    ) -> None:
        moves = [m for m in detect_moves(bars, threshold) if m.date >= start]
        if not moves:
            return
        market = self._prices.daily_changes(MARKET_BENCHMARK, start, end)
        sector_etf = sector_etf_for(company.sector)
        sector = self._prices.daily_changes(sector_etf, start, end) if sector_etf else {}
        for move in moves:
            self._repository.upsert_movement(
                company.ticker, move, market.get(move.date), sector.get(move.date), threshold
            )

    def _explain(
        self, company: CompanyProfile, bars: list[PriceBar], movements: list[Movement]
    ) -> None:
        if not movements:
            return
        previous_close = _previous_closes(bars)
        sector_etf = sector_etf_for(company.sector)
        contexts = [
            (movement, _context(company, movement, previous_close, sector_etf))
            for movement in movements
        ]
        with ThreadPoolExecutor(max_workers=self._settings.explain_concurrency) as pool:
            list(pool.map(lambda pair: self._explain_one(*pair), contexts))

    def _explain_one(self, movement: Movement, context: MoveContext) -> None:
        # Every model call made for this move (agent turns, specialists) is metered, so the
        # cost is recorded whether the investigation succeeds or fails.
        with metering() as meter:
            try:
                explanation = self._explainer.explain(context)
            except Exception as error:  # one bad move must not fail the whole report
                logger.warning(
                    "Explaining %s %s failed", movement.ticker, movement.date, exc_info=True
                )
                self._repository.mark_failed(
                    movement.id, str(error) or type(error).__name__, meter.total.cost_usd
                )
                return
            finally:
                self._repository.record_model_calls(
                    meter.calls, kind="investigation", ticker=movement.ticker
                )
        usage = meter.total if meter.total.calls else None
        logger.info(
            "Explained %s %s: %s",
            movement.ticker,
            movement.date,
            _describe(usage),
        )
        self._repository.save_explanation(movement.id, replace(explanation, usage=usage))


def _previous_closes(bars: list[PriceBar]) -> dict[date, float]:
    return {current.date: previous.close for previous, current in zip(bars, bars[1:], strict=False)}


def _describe(usage: Usage | None) -> str:
    if usage is None:
        return "no model calls"
    cost = f"${usage.cost_usd:.4f}" if usage.cost_usd is not None else "cost unknown"
    return (
        f"{usage.calls} calls, {usage.input_tokens} input tokens "
        f"({usage.cached_input_tokens} cached), {usage.output_tokens} output tokens, {cost}"
    )


def _context(
    company: CompanyProfile,
    movement: Movement,
    previous_close: dict[date, float],
    sector_etf: str | None,
) -> MoveContext:
    prior = previous_close.get(movement.date, 0.0)
    return MoveContext(
        company=company,
        move=DetectedMove(
            date=movement.date,
            previous_close=prior,
            close=prior * (1 + movement.pct_change / 100),
            pct_change=movement.pct_change,
        ),
        market_pct_change=movement.market_pct_change,
        sector_etf=sector_etf if movement.sector_pct_change is not None else None,
        sector_pct_change=movement.sector_pct_change,
    )
