"""Pushed signal: how the stock moved compared with the market and its sector that day."""

from stock_explainer.domain import EvidenceItem, MoveContext, SourceType
from stock_explainer.prices import MARKET_BENCHMARK
from stock_explainer.signals.base import SignalSource


def _signed(pct: float) -> str:
    return f"{pct:+.2f}%"


class MarketContextSource(SignalSource):
    name = "market_context"

    def collect(self, context: MoveContext) -> list[EvidenceItem]:
        ticker = context.company.ticker
        day = context.move.date.isoformat()
        parts = [f"{ticker} closed {_signed(context.move.pct_change)} on {day}."]
        if context.market_pct_change is not None:
            parts.append(
                f"The S&P 500 ({MARKET_BENCHMARK}) moved {_signed(context.market_pct_change)}; "
                f"{ticker} moved {_signed(context.move.pct_change - context.market_pct_change)} "
                "relative to the market."
            )
        if context.sector_pct_change is not None and context.sector_etf:
            parts.append(
                f"Its sector ETF ({context.sector_etf}, {context.company.sector}) moved "
                f"{_signed(context.sector_pct_change)}."
            )
        if len(parts) == 1:
            return []  # no benchmark data, nothing useful to add
        return [
            EvidenceItem(
                source_type=SourceType.MARKET_DATA,
                source_name=self.name,
                uri=f"market://{ticker}/{day}",
                title=f"{ticker} vs market and sector on {day}",
                published_at=day,
                excerpt=" ".join(parts),
                metadata={
                    "market_benchmark": MARKET_BENCHMARK,
                    "market_pct_change": context.market_pct_change,
                    "sector_etf": context.sector_etf,
                    "sector_pct_change": context.sector_pct_change,
                },
            )
        ]
