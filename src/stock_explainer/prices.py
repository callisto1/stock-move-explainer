"""Daily prices and company profiles, cached in SQLite and fetched from yfinance on a miss."""

import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Protocol
from zoneinfo import ZoneInfo

from stock_explainer.domain import CompanyProfile, PriceBar
from stock_explainer.movements import daily_pct_changes
from stock_explainer.storage import Repository

logger = logging.getLogger(__name__)

MARKET_BENCHMARK = "SPY"

# yfinance sector names -> SPDR sector ETFs, used as the "industry moved too" signal.
SECTOR_ETFS = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Energy": "XLE",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Industrials": "XLI",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Basic Materials": "XLB",
    "Communication Services": "XLC",
}

# Far enough back to find the previous trading day's close across weekends and holidays.
PREVIOUS_CLOSE_LOOKBACK = timedelta(days=7)
MARKET_TIMEZONE = ZoneInfo("America/New_York")
# Cached and freshly fetched closes for the same day may differ by rounding; more than this
# means the provider re-based its adjusted history (a split or dividend).
BASIS_TOLERANCE = 0.001
BASIS_CHECK_OVERLAP = timedelta(days=7)  # always spans at least one trading day


def market_today(now: datetime | None = None) -> date:
    """Today's date on US markets, whatever the server's timezone."""
    return (now or datetime.now(MARKET_TIMEZONE)).astimezone(MARKET_TIMEZONE).date()


def sector_etf_for(sector: str | None) -> str | None:
    return SECTOR_ETFS.get(sector) if sector else None


class TickerNotFoundError(Exception):
    def __init__(self, ticker: str):
        super().__init__(f"No price data found for ticker '{ticker}'")
        self.ticker = ticker


class PriceProvider(Protocol):
    def fetch_daily_bars(self, ticker: str, start: date, end: date) -> list[PriceBar]:
        """Daily bars with `start <= date <= end`, split- and dividend-adjusted."""
        ...

    def fetch_profile(self, ticker: str) -> CompanyProfile | None:
        """None when the ticker is unknown."""
        ...


class YFinancePriceProvider:
    def fetch_daily_bars(self, ticker: str, start: date, end: date) -> list[PriceBar]:
        import yfinance as yf

        # Adjusted prices, so a stock split does not show up as a -50% "move".
        frame = yf.Ticker(ticker).history(
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),  # yfinance's end is exclusive
            interval="1d",
            auto_adjust=True,
        )
        frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
        return [
            PriceBar(
                date=index.date(),
                open=float(row["Open"]),
                high=float(row["High"]),
                low=float(row["Low"]),
                close=float(row["Close"]),
                volume=int(row.get("Volume", 0) or 0),
            )
            for index, row in frame.iterrows()
        ]

    def fetch_profile(self, ticker: str) -> CompanyProfile | None:
        import yfinance as yf

        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:  # yfinance raises a variety of errors for unknown symbols
            logger.warning("Could not load profile for %s", ticker, exc_info=True)
            return None
        name = info.get("longName") or info.get("shortName")
        if not name:
            return None
        return CompanyProfile(ticker, name, info.get("sector"), info.get("industry"))


class PriceService:
    def __init__(
        self,
        repository: Repository,
        provider: PriceProvider,
        today: Callable[[], date] = market_today,
    ):
        self._repository = repository
        self._provider = provider
        self._today = today

    def get_company(self, ticker: str) -> CompanyProfile:
        profile = self._repository.get_company(ticker)
        if profile is None:
            profile = self._provider.fetch_profile(ticker)
            if profile is None:
                raise TickerNotFoundError(ticker)
            self._repository.upsert_company(profile)
        return profile

    def get_bars(self, ticker: str, start: date, end: date) -> list[PriceBar]:
        """Bars for `start..end`, preceded by the last bar before `start` (when one exists)
        so the first day in the window has a previous close to compare against."""
        today = self._today()
        end = min(end, today)
        fetch_start = start - PREVIOUS_CLOSE_LOOKBACK
        self._ensure_cached(ticker, fetch_start, end, today)

        bars = self._repository.get_prices(ticker, fetch_start, end)
        before = [b for b in bars if b.date < start]
        within = [b for b in bars if b.date >= start]
        return before[-1:] + within

    def _ensure_cached(self, ticker: str, start: date, end: date, today: date) -> None:
        coverage = self._repository.get_coverage(ticker)
        if coverage is None:
            missing = [(start, end)]
        else:
            # Each missing segment overlaps the cache by a few days, so the overlapping
            # closes can be compared without an extra request (see _basis_changed).
            covered_start, covered_end = coverage
            missing = []
            if start < covered_start:
                missing.append((start, covered_start + BASIS_CHECK_OVERLAP))
            if end > covered_end:
                missing.append((covered_end - BASIS_CHECK_OVERLAP, end))
        if not missing:
            return

        fetched = [
            (segment, self._provider.fetch_daily_bars(ticker, *segment)) for segment in missing
        ]
        if coverage is None:
            bars = fetched[0][1]
            if not bars and self._provider.fetch_profile(ticker) is None:
                raise TickerNotFoundError(ticker)
        elif any(self._basis_changed(ticker, bars, *coverage) for _, bars in fetched):
            # The provider re-based its adjusted history since we cached it (a split or a
            # dividend), so old and new bars are not comparable: fetch everything again.
            logger.info("Adjusted prices for %s changed; refetching history", ticker)
            full_start, full_end = min(start, coverage[0]), max(end, coverage[1])
            bars = self._provider.fetch_daily_bars(ticker, full_start, full_end)
            if not bars:
                # Keep the old, internally consistent cache rather than mixing bases.
                logger.warning("Refetch for %s returned nothing; keeping cached prices", ticker)
                return
            self._repository.replace_prices(ticker, bars)
            start, end, coverage, fetched = full_start, full_end, None, []

        for _, bars in fetched:
            self._repository.upsert_prices(ticker, bars)

        # Today's session may still be open, so coverage stops at yesterday and today's
        # bar is fetched again next time.
        settled_end = min(end, today - timedelta(days=1))
        new_start = start if coverage is None else min(start, coverage[0])
        new_end = settled_end if coverage is None else max(settled_end, coverage[1])
        if new_end >= new_start:
            self._repository.set_coverage(ticker, new_start, new_end)

    def _basis_changed(
        self, ticker: str, fresh: list[PriceBar], covered_start: date, covered_end: date
    ) -> bool:
        """True if a freshly fetched close disagrees with the cached close for a settled day.
        Days after the covered range (such as today's still-moving bar) are not compared."""
        fresh = [b for b in fresh if covered_start <= b.date <= covered_end]
        if not fresh:
            return False
        cached = {
            b.date: b.close
            for b in self._repository.get_prices(ticker, fresh[0].date, fresh[-1].date)
        }
        return any(
            bar.date in cached
            and cached[bar.date] > 0
            and abs(bar.close / cached[bar.date] - 1) > BASIS_TOLERANCE
            for bar in fresh
        )

    def daily_changes(self, ticker: str, start: date, end: date) -> dict[date, float]:
        """Daily % changes for a benchmark. Benchmarks only add context, so a failure
        here is logged and returns nothing rather than failing the whole request."""
        try:
            bars = self.get_bars(ticker, start, end)
        except Exception:
            logger.warning("Benchmark %s unavailable", ticker, exc_info=True)
            return {}
        return {d: pct for d, pct in daily_pct_changes(bars).items() if start <= d <= end}
