"""Detecting major moves: close-to-close daily change at or above a threshold."""

from collections.abc import Iterable
from datetime import date

from stock_explainer.domain import DetectedMove, PriceBar


def _consecutive_pairs(bars: Iterable[PriceBar]) -> list[tuple[PriceBar, PriceBar]]:
    ordered = sorted(bars, key=lambda b: b.date)
    return [
        (previous, current)
        for previous, current in zip(ordered, ordered[1:], strict=False)
        if previous.close > 0
    ]


def _pct_change(previous_close: float, close: float) -> float:
    return (close / previous_close - 1.0) * 100.0


def daily_pct_changes(bars: Iterable[PriceBar]) -> dict[date, float]:
    """Close-to-close % change for every bar that has a usable previous close."""
    return {
        current.date: _pct_change(previous.close, current.close)
        for previous, current in _consecutive_pairs(bars)
    }


def detect_moves(bars: Iterable[PriceBar], threshold_pct: float) -> list[DetectedMove]:
    """Days whose absolute close-to-close change is at least `threshold_pct`, oldest first."""
    moves = []
    for previous, current in _consecutive_pairs(bars):
        pct_change = _pct_change(previous.close, current.close)
        # Round before comparing so a move of exactly the threshold isn't lost to float error.
        if round(abs(pct_change), 9) >= threshold_pct:
            moves.append(
                DetectedMove(
                    date=current.date,
                    previous_close=previous.close,
                    close=current.close,
                    pct_change=pct_change,
                )
            )
    return moves
