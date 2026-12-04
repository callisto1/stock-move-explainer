from datetime import date

import pytest

from stock_explainer.domain import Direction, PriceBar
from stock_explainer.movements import daily_pct_changes, detect_moves


def bar(day: int, close: float) -> PriceBar:
    return PriceBar(date(2026, 3, day), close, close, close, close, 1_000)


def test_flags_days_at_or_above_threshold_in_either_direction():
    bars = [bar(2, 100.0), bar(3, 102.0), bar(4, 101.0), bar(5, 98.0)]

    moves = detect_moves(bars, threshold_pct=2.0)

    assert [(m.date.day, round(m.pct_change, 2)) for m in moves] == [(3, 2.0), (5, -2.97)]
    assert [m.direction for m in moves] == [Direction.UP, Direction.DOWN]


def test_change_just_below_threshold_is_not_a_move():
    moves = detect_moves([bar(2, 100.0), bar(3, 101.99)], threshold_pct=2.0)

    assert moves == []


def test_first_bar_is_never_a_move_because_it_has_no_previous_close():
    assert detect_moves([bar(2, 100.0)], threshold_pct=2.0) == []
    assert detect_moves([], threshold_pct=2.0) == []


def test_bars_are_compared_in_date_order_even_if_given_unsorted():
    moves = detect_moves([bar(3, 110.0), bar(2, 100.0)], threshold_pct=2.0)

    assert len(moves) == 1
    assert moves[0].previous_close == 100.0
    assert moves[0].pct_change == pytest.approx(10.0)


def test_non_positive_previous_close_is_skipped():
    assert detect_moves([bar(2, 0.0), bar(3, 5.0)], threshold_pct=2.0) == []


def test_daily_pct_changes_maps_each_date_after_the_first():
    changes = daily_pct_changes([bar(2, 100.0), bar(3, 99.0), bar(4, 99.0)])

    assert changes == {date(2026, 3, 3): pytest.approx(-1.0), date(2026, 3, 4): 0.0}
