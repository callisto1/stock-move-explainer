from datetime import date

import pytest

from stock_explainer.config import Settings
from stock_explainer.domain import (
    CompanyProfile,
    EvidenceItem,
    Explanation,
    MovementStatus,
    PriceBar,
    PrimaryDriver,
    SourceType,
)
from stock_explainer.explainer.agent import ExplanationError
from stock_explainer.prices import PriceService
from stock_explainer.reports import ReportService
from stock_explainer.storage import Repository
from tests.fakes import FakeExplainer, FakePriceProvider

TODAY = date(2026, 3, 13)

# Mon 2 .. Fri 13 March 2026. NVDA moves +5% on the 4th, -3% on the 10th, +2.5% on the 12th.
NVDA_CLOSES = {
    2: 100.0,
    3: 100.0,
    4: 105.0,
    5: 105.5,
    6: 105.0,
    9: 105.0,
    10: 101.85,
    11: 102.0,
    12: 104.55,
    13: 104.0,
}
SPY_CLOSES = {
    2: 500.0,
    3: 500.0,
    4: 505.0,
    5: 505.0,
    6: 505.0,
    9: 505.0,
    10: 490.0,
    11: 490.0,
    12: 490.0,
    13: 490.0,
}


def bars(closes: dict[int, float]) -> list[PriceBar]:
    return [PriceBar(date(2026, 3, d), c, c, c, c, 1) for d, c in closes.items()]


@pytest.fixture
def provider():
    p = FakePriceProvider()
    p.add("NVDA", bars(NVDA_CLOSES), CompanyProfile("NVDA", "NVIDIA", "Technology", "Semis"))
    p.add("SPY", bars(SPY_CLOSES))
    return p  # no XLK data: the sector benchmark is unavailable


def make_service(tmp_path, provider, explainer, today=TODAY, **settings):
    repo = Repository(tmp_path / "t.db")
    settings = Settings(**{"move_threshold_pct": 2.0, "max_moves_explained": 10, **settings})
    prices = PriceService(repo, provider, today=lambda: today)
    return ReportService(settings, repo, prices, explainer, today=lambda: today)


def test_report_detects_moves_with_market_context_and_explains_them(tmp_path, provider):
    explainer = FakeExplainer()
    service = make_service(tmp_path, provider, explainer)

    report = service.build_report("NVDA", date(2026, 3, 2), date(2026, 3, 13))

    assert report.company.name == "NVIDIA"
    assert [(m.date.day, round(m.pct_change, 1)) for m in report.movements] == [
        (4, 5.0),
        (10, -3.0),
        (12, 2.5),
    ]
    assert report.movements[0].market_pct_change == pytest.approx(1.0)
    assert report.movements[0].sector_pct_change is None
    assert all(m.status is MovementStatus.EXPLAINED for m in report.movements)
    assert [b.date.day for b in report.prices][0] == 2  # previous-close padding not returned
    # The agent saw the market move for that day.
    assert explainer.contexts[0].market_pct_change == pytest.approx(1.0)


def test_explanations_are_cached_between_requests(tmp_path, provider):
    explainer = FakeExplainer()
    service = make_service(tmp_path, provider, explainer)
    service.build_report("NVDA", date(2026, 3, 2), date(2026, 3, 13))

    service.build_report("NVDA", date(2026, 3, 2), date(2026, 3, 13))

    assert len(explainer.contexts) == 3


def test_only_the_largest_moves_are_explained_per_request(tmp_path, provider):
    explainer = FakeExplainer()
    service = make_service(tmp_path, provider, explainer, max_moves_explained=2)

    report = service.build_report("NVDA", date(2026, 3, 2), date(2026, 3, 13))

    statuses = {m.date.day: m.status for m in report.movements}
    assert statuses == {
        4: MovementStatus.EXPLAINED,
        10: MovementStatus.EXPLAINED,
        12: MovementStatus.PENDING,
    }


def test_failed_explanation_is_recorded_and_retried_next_time(tmp_path, provider):
    failing = FakeExplainer(error=ExplanationError("agent gave up"))
    service = make_service(tmp_path, provider, failing)

    report = service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4))

    [movement] = report.movements
    assert movement.status is MovementStatus.FAILED
    assert movement.error == "agent gave up"

    service._explainer = FakeExplainer()
    [movement] = service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4)).movements
    assert movement.status is MovementStatus.EXPLAINED


def test_unexpected_explainer_errors_do_not_fail_the_report(tmp_path, provider):
    service = make_service(tmp_path, provider, FakeExplainer(error=RuntimeError("boom")))

    [movement] = service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4)).movements

    assert movement.status is MovementStatus.FAILED
    assert "boom" in movement.error


def test_refresh_re_explains_moves_that_already_have_explanations(tmp_path, provider):
    explainer = FakeExplainer()
    service = make_service(tmp_path, provider, explainer)
    service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4))

    explainer.explanation = Explanation("New view", PrimaryDriver.MACRO, [], ["exa"])
    report = service.refresh("NVDA", date(2026, 3, 4), date(2026, 3, 4))

    assert report.movements[0].explanation.summary == "New view"
    assert len(explainer.contexts) == 2


def test_raising_the_threshold_hides_smaller_stored_moves(tmp_path, provider):
    make_service(tmp_path, provider, FakeExplainer()).build_report(
        "NVDA", date(2026, 3, 2), date(2026, 3, 13)
    )

    stricter = make_service(tmp_path, provider, FakeExplainer(), move_threshold_pct=4.0)
    report = stricter.build_report("NVDA", date(2026, 3, 2), date(2026, 3, 13))

    assert [m.date.day for m in report.movements] == [4]
    assert report.threshold_pct == 4.0


def test_window_with_no_moves_has_empty_movements(tmp_path, provider):
    service = make_service(tmp_path, provider, FakeExplainer())

    report = service.build_report("NVDA", date(2026, 3, 5), date(2026, 3, 9))

    assert report.movements == []
    assert len(report.prices) == 3


def test_explained_evidence_is_persisted(tmp_path, provider):
    explainer = FakeExplainer()
    explainer.explanation = Explanation(
        "Beat",
        PrimaryDriver.COMPANY,
        [FakeExplainer.ranked(EvidenceItem(SourceType.NEWS, "exa", "https://n", "Beat"))],
        ["exa"],
    )
    service = make_service(tmp_path, provider, explainer)

    [movement] = service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4)).movements

    assert movement.explanation.evidence[0].item.uri == "https://n"


def test_todays_move_is_recorded_but_not_explained_while_the_session_may_be_open(
    tmp_path, provider
):
    explainer = FakeExplainer()
    service = make_service(tmp_path, provider, explainer, today=date(2026, 3, 12))

    report = service.build_report("NVDA", date(2026, 3, 11), date(2026, 3, 12))

    [movement] = report.movements
    assert movement.date == date(2026, 3, 12)
    assert movement.status is MovementStatus.PENDING
    assert explainer.contexts == []


# --- retry budget and in-flight guard ------------------------------------------------


def test_failed_moves_are_retried_by_get_only_up_to_the_attempt_budget(tmp_path, provider):
    failing = FakeExplainer(error=ExplanationError("no credits"))
    service = make_service(tmp_path, provider, failing, max_explain_attempts=2)

    for _ in range(4):
        [movement] = service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4)).movements

    assert len(failing.contexts) == 2
    assert movement.status is MovementStatus.FAILED
    assert movement.failed_attempts == 2


def test_refresh_retries_a_move_that_used_up_its_budget_and_success_resets_it(tmp_path, provider):
    explainer = FakeExplainer(error=ExplanationError("no credits"))
    service = make_service(tmp_path, provider, explainer, max_explain_attempts=1)
    service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4))
    service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4))
    assert len(explainer.contexts) == 1

    explainer.error = None
    [movement] = service.refresh("NVDA", date(2026, 3, 4), date(2026, 3, 4)).movements

    assert movement.status is MovementStatus.EXPLAINED
    assert movement.failed_attempts == 0


def test_a_move_being_explained_by_another_request_is_not_explained_twice(tmp_path, provider):
    import threading

    started, release = threading.Event(), threading.Event()

    class SlowExplainer(FakeExplainer):
        def explain(self, context):
            started.set()
            release.wait(timeout=5)
            return super().explain(context)

    explainer = SlowExplainer()
    service = make_service(tmp_path, provider, explainer)
    window = (date(2026, 3, 4), date(2026, 3, 4))
    first = threading.Thread(target=service.build_report, args=("NVDA", *window))
    first.start()
    started.wait(timeout=5)

    [movement] = service.build_report("NVDA", *window).movements  # concurrent request
    release.set()
    first.join(timeout=5)

    assert len(explainer.contexts) == 1
    assert movement.status is MovementStatus.PENDING
    [movement] = service.build_report("NVDA", *window).movements
    assert movement.status is MovementStatus.EXPLAINED


# --- cost tracking -------------------------------------------------------------------


class MeteredExplainer(FakeExplainer):
    """Records model usage the way a real provider would, then explains or fails."""

    def __init__(self, cost: float, error: Exception | None = None):
        super().__init__(error=error)
        self.cost = cost

    def explain(self, context):
        from stock_explainer.llm.usage import Usage, record_usage

        record_usage(Usage(1000, 100, 400, 0, self.cost))
        record_usage(Usage(500, 50, 0, 0, self.cost))
        return super().explain(context)


def test_explanation_cost_is_stored_with_the_move(tmp_path, provider):
    service = make_service(tmp_path, provider, MeteredExplainer(cost=0.01))

    [movement] = service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4)).movements

    usage = movement.explanation.usage
    assert (usage.input_tokens, usage.output_tokens, usage.cached_input_tokens) == (1500, 150, 400)
    assert usage.cost_usd == pytest.approx(0.02)
    assert movement.total_cost_usd == pytest.approx(0.02)


def test_total_cost_includes_failed_attempts_and_refreshes(tmp_path, provider):
    explainer = MeteredExplainer(cost=0.01, error=ExplanationError("gave up"))
    service = make_service(tmp_path, provider, explainer)
    service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4))  # failed: $0.02

    explainer.error = None
    service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4))  # explained: $0.02
    [movement] = service.refresh("NVDA", date(2026, 3, 4), date(2026, 3, 4)).movements  # $0.02

    assert movement.explanation.usage.cost_usd == pytest.approx(0.02)
    assert movement.total_cost_usd == pytest.approx(0.06)


# --- read-only view and background investigation --------------------------------------


def test_stored_report_reads_the_database_only(tmp_path, provider):
    explainer = FakeExplainer()
    service = make_service(tmp_path, provider, explainer, max_moves_explained=2)
    service.build_report("NVDA", date(2026, 3, 2), date(2026, 3, 13))
    provider.calls.clear()
    explainer.contexts.clear()

    report = service.stored_report("NVDA")

    assert provider.calls == [] and explainer.contexts == []
    assert [m.date.day for m in report.movements] == [4, 10, 12]
    assert report.prices == [] and report.start <= date(2026, 3, 4)
    assert report.investigating == frozenset()


def test_stored_report_for_an_unknown_ticker_is_not_found(tmp_path, provider):
    from stock_explainer.prices import TickerNotFoundError

    with pytest.raises(TickerNotFoundError):
        make_service(tmp_path, provider, FakeExplainer()).stored_report("NVDA")


def test_investigation_runs_in_the_background_and_reports_progress(tmp_path, provider):
    import threading

    release = threading.Event()

    class GatedExplainer(FakeExplainer):
        def explain(self, context):
            release.wait(timeout=5)
            return super().explain(context)

    explainer = GatedExplainer()
    service = make_service(tmp_path, provider, explainer)

    started = service.start_investigation("NVDA", date(2026, 3, 2), date(2026, 3, 13))

    assert {m.status for m in started.movements} == {MovementStatus.PENDING}
    assert started.investigating == {m.id for m in started.movements}
    assert service.stored_report("NVDA").investigating == started.investigating

    release.set()
    assert service.wait_until_idle(timeout=5)
    done = service.stored_report("NVDA")
    assert {m.status for m in done.movements} == {MovementStatus.EXPLAINED}
    assert done.investigating == frozenset()
    service.close()


def test_a_second_request_does_not_queue_moves_already_being_investigated(tmp_path, provider):
    import threading

    release = threading.Event()

    class GatedExplainer(FakeExplainer):
        def explain(self, context):
            release.wait(timeout=5)
            return super().explain(context)

    explainer = GatedExplainer()
    service = make_service(tmp_path, provider, explainer)
    service.start_investigation("NVDA", date(2026, 3, 2), date(2026, 3, 13))

    service.start_investigation("NVDA", date(2026, 3, 2), date(2026, 3, 13))
    release.set()
    service.wait_until_idle(timeout=5)

    assert len(explainer.contexts) == 3
    service.close()


def test_forced_investigation_retries_a_move_that_used_up_its_budget(tmp_path, provider):
    explainer = FakeExplainer(error=ExplanationError("no credits"))
    service = make_service(tmp_path, provider, explainer, max_explain_attempts=1)
    service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4))
    explainer.error = None

    service.start_investigation("NVDA", date(2026, 3, 4), date(2026, 3, 4))
    service.wait_until_idle(timeout=5)
    assert service.stored_report("NVDA").movements[0].status is MovementStatus.FAILED

    service.start_investigation("NVDA", date(2026, 3, 4), date(2026, 3, 4), force=True)
    service.wait_until_idle(timeout=5)
    assert service.stored_report("NVDA").movements[0].status is MovementStatus.EXPLAINED
    service.close()


def test_ticker_list_counts_moves_being_investigated(tmp_path, provider):
    import threading

    release = threading.Event()

    class GatedExplainer(FakeExplainer):
        def explain(self, context):
            release.wait(timeout=5)
            return super().explain(context)

    service = make_service(tmp_path, provider, GatedExplainer())
    service.start_investigation("NVDA", date(2026, 3, 2), date(2026, 3, 13))

    [summary] = service.list_tickers()
    assert (summary.pending, summary.investigating) == (3, 3)

    release.set()
    service.wait_until_idle(timeout=5)
    [summary] = service.list_tickers()
    assert (summary.explained, summary.investigating) == (3, 0)
    service.close()


def test_investigation_calls_go_into_the_ledger_whether_they_succeed_or_fail(tmp_path, provider):
    explainer = MeteredExplainer(cost=0.01, error=ExplanationError("gave up"))
    service = make_service(tmp_path, provider, explainer)
    service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4))  # fails: 2 calls
    explainer.error = None
    service.build_report("NVDA", date(2026, 3, 4), date(2026, 3, 4))  # succeeds: 2 calls

    summary = service._repository.usage_summary()

    assert summary.totals.calls == 4
    assert summary.totals.cost_usd == pytest.approx(0.04)
    assert [(r.key, r.calls) for r in summary.by_kind] == [("investigation", 4)]
    assert [r.key for r in summary.by_ticker] == ["NVDA"]
