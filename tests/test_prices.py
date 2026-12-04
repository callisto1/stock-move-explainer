from datetime import date, timedelta

import pytest

from stock_explainer.domain import CompanyProfile, PriceBar
from stock_explainer.prices import PriceService, TickerNotFoundError, sector_etf_for
from stock_explainer.storage import Repository
from tests.fakes import FakePriceProvider

TODAY = date(2026, 3, 31)


def bars_between(start: date, end: date, close: float = 100.0) -> list[PriceBar]:
    days = (end - start).days + 1
    return [
        PriceBar(start + timedelta(d), close, close, close, close, 1)
        for d in range(days)
        if (start + timedelta(d)).weekday() < 5
    ]


@pytest.fixture
def provider():
    p = FakePriceProvider()
    p.add(
        "NVDA",
        bars_between(date(2025, 1, 1), TODAY),
        CompanyProfile("NVDA", "NVIDIA", "Technology", "Semiconductors"),
    )
    return p


@pytest.fixture
def service(tmp_path, provider):
    return PriceService(Repository(tmp_path / "t.db"), provider, today=lambda: TODAY)


def test_bars_cover_requested_window_plus_previous_close(service):
    bars = service.get_bars("NVDA", date(2026, 3, 2), date(2026, 3, 6))

    # 2026-03-02 is a Monday, so the previous close is Friday 2026-02-27.
    assert bars[0].date == date(2026, 2, 27)
    assert bars[-1].date == date(2026, 3, 6)


def test_second_request_inside_cached_window_does_not_refetch(service, provider):
    service.get_bars("NVDA", date(2026, 3, 2), date(2026, 3, 20))
    calls = len(provider.calls)

    service.get_bars("NVDA", date(2026, 3, 5), date(2026, 3, 10))

    assert len(provider.calls) == calls


def test_wider_request_fetches_only_missing_edges_plus_a_small_overlap(service, provider):
    service.get_bars("NVDA", date(2026, 3, 9), date(2026, 3, 13))
    provider.calls.clear()

    bars = service.get_bars("NVDA", date(2026, 3, 2), date(2026, 3, 20))

    # Coverage was Mar 2 - Mar 13 (the window plus the previous-close lookback); each new
    # segment overlaps it by a week so cached closes can be checked for a re-based history.
    assert [(start, end) for _, start, end in provider.calls] == [
        (date(2026, 2, 23), date(2026, 3, 9)),
        (date(2026, 3, 6), date(2026, 3, 20)),
    ]
    assert bars[-1].date == date(2026, 3, 20)


def test_today_is_always_refetched_because_the_session_may_be_open(service, provider):
    service.get_bars("NVDA", date(2026, 3, 20), TODAY)
    provider.calls.clear()

    service.get_bars("NVDA", date(2026, 3, 20), TODAY)

    # Coverage ends yesterday, so only the overlap week and today are fetched again.
    assert [(start, end) for _, start, end in provider.calls] == [
        (TODAY - timedelta(days=8), TODAY)
    ]


def test_unknown_ticker_raises(service):
    with pytest.raises(TickerNotFoundError):
        service.get_bars("ZZZZ", date(2026, 3, 2), date(2026, 3, 6))


def test_company_profile_is_fetched_once_then_cached(service, provider):
    first = service.get_company("NVDA")
    second = service.get_company("NVDA")

    assert first == second
    assert provider.profile_calls == ["NVDA"]


def test_daily_change_for_a_benchmark_on_a_date(service, provider):
    provider.add(
        "SPY",
        [
            PriceBar(date(2026, 3, 2), 1, 1, 1, 100.0, 1),
            PriceBar(date(2026, 3, 3), 1, 1, 1, 97.0, 1),
        ],
    )

    changes = service.daily_changes("SPY", date(2026, 3, 3), date(2026, 3, 3))

    assert changes == {date(2026, 3, 3): pytest.approx(-3.0)}


def test_benchmark_failure_returns_no_changes_instead_of_raising(service):
    assert service.daily_changes("NOPE", date(2026, 3, 3), date(2026, 3, 3)) == {}


@pytest.mark.parametrize(
    ("sector", "etf"),
    [("Technology", "XLK"), ("Energy", "XLE"), (None, None), ("Unknown sector", None)],
)
def test_sector_etf_lookup(sector, etf):
    assert sector_etf_for(sector) == etf
