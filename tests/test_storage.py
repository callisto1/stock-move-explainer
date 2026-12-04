from datetime import date

import pytest

from stock_explainer.domain import (
    Category,
    CompanyProfile,
    DetectedMove,
    EvidenceItem,
    Explanation,
    MovementStatus,
    PriceBar,
    PrimaryDriver,
    RankedEvidence,
    SourceType,
)
from stock_explainer.storage import Repository


@pytest.fixture
def repo(tmp_path):
    return Repository(tmp_path / "test.db")


def move(day: int, pct: float) -> DetectedMove:
    return DetectedMove(date(2026, 3, day), 100.0, 100.0 + pct, pct)


def news(uri: str, title: str = "headline") -> EvidenceItem:
    return EvidenceItem(SourceType.NEWS, "exa", uri, title, "2026-03-03", "excerpt")


def explanation(*items: EvidenceItem) -> Explanation:
    return Explanation(
        summary="Earnings beat",
        primary_driver=PrimaryDriver.COMPANY,
        evidence=[
            RankedEvidence(i + 1, 0.9 - i * 0.1, Category.COMPANY, "why", item)
            for i, item in enumerate(items)
        ],
        sources_consulted=["exa"],
    )


def test_prices_round_trip_in_date_order(repo):
    bars = [
        PriceBar(date(2026, 3, 3), 1, 2, 0.5, 1.5, 10),
        PriceBar(date(2026, 3, 2), 1, 2, 0.5, 1.2, 10),
    ]
    repo.upsert_prices("NVDA", bars)

    stored = repo.get_prices("NVDA", date(2026, 3, 1), date(2026, 3, 31))

    assert [b.date.day for b in stored] == [2, 3]
    assert repo.get_prices("AMD", date(2026, 3, 1), date(2026, 3, 31)) == []


def test_coverage_is_none_until_set(repo):
    assert repo.get_coverage("NVDA") is None

    repo.set_coverage("NVDA", date(2026, 1, 1), date(2026, 3, 1))

    assert repo.get_coverage("NVDA") == (date(2026, 1, 1), date(2026, 3, 1))


def test_new_movement_is_pending_without_explanation(repo):
    repo.upsert_movement("NVDA", move(3, 4.2), -0.3, 1.1, 2.0)

    [stored] = repo.list_movements("NVDA", date(2026, 3, 1), date(2026, 3, 31), 2.0)

    assert stored.status is MovementStatus.PENDING
    assert stored.explanation is None
    assert stored.market_pct_change == -0.3


def test_saved_explanation_comes_back_ranked(repo):
    movement_id = repo.upsert_movement("NVDA", move(3, 4.2), None, None, 2.0)

    repo.save_explanation(movement_id, explanation(news("https://a"), news("https://b")))

    stored = repo.get_movement("NVDA", date(2026, 3, 3))
    assert stored.status is MovementStatus.EXPLAINED
    assert [e.rank for e in stored.explanation.evidence] == [1, 2]
    assert [e.item.uri for e in stored.explanation.evidence] == ["https://a", "https://b"]
    assert stored.explanation.sources_consulted == ["exa"]


def test_re_detecting_a_move_keeps_its_explanation(repo):
    movement_id = repo.upsert_movement("NVDA", move(3, 4.2), None, None, 2.0)
    repo.save_explanation(movement_id, explanation(news("https://a")))

    same_id = repo.upsert_movement("NVDA", move(3, 4.2), 0.1, 0.2, 2.0)

    assert same_id == movement_id
    stored = repo.get_movement("NVDA", date(2026, 3, 3))
    assert stored.status is MovementStatus.EXPLAINED
    assert stored.market_pct_change == 0.1


def test_evidence_shared_by_two_moves_is_stored_once(repo):
    first = repo.upsert_movement("NVDA", move(3, 4.2), None, None, 2.0)
    second = repo.upsert_movement("NVDA", move(4, -3.0), None, None, 2.0)

    repo.save_explanation(first, explanation(news("https://shared", "v1")))
    repo.save_explanation(second, explanation(news("https://shared", "v2")))

    movements = repo.list_movements("NVDA", date(2026, 3, 1), date(2026, 3, 31), 2.0)
    titles = [m.explanation.evidence[0].item.title for m in movements]
    assert titles == ["v2", "v2"]


def test_list_movements_hides_moves_below_the_current_threshold(repo):
    repo.upsert_movement("NVDA", move(3, 2.5), None, None, 2.0)
    repo.upsert_movement("NVDA", move(4, -5.0), None, None, 2.0)

    stored = repo.list_movements("NVDA", date(2026, 3, 1), date(2026, 3, 31), 3.0)

    assert [m.date.day for m in stored] == [4]


def test_failed_movement_records_error(repo):
    movement_id = repo.upsert_movement("NVDA", move(3, 4.2), None, None, 2.0)

    repo.mark_failed(movement_id, "agent timed out")

    stored = repo.get_movement("NVDA", date(2026, 3, 3))
    assert stored.status is MovementStatus.FAILED
    assert stored.error == "agent timed out"


def test_company_upsert_replaces_profile(repo):
    repo.upsert_company(CompanyProfile("NVDA", "Nvidia", None, None))
    repo.upsert_company(CompanyProfile("NVDA", "NVIDIA Corp", "Technology", "Semiconductors"))

    assert repo.get_company("NVDA") == CompanyProfile(
        "NVDA", "NVIDIA Corp", "Technology", "Semiconductors"
    )


def test_chat_messages_round_trip_in_order(repo):
    repo.create_chat_session("s1")
    repo.append_chat_messages(
        "s1",
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": [{"t": 1}]}],
    )

    assert repo.chat_session_exists("s1")
    assert not repo.chat_session_exists("s2")
    assert repo.get_chat_messages("s1") == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"t": 1}]},
    ]


def test_database_from_an_earlier_version_gains_new_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE movements (id INTEGER PRIMARY KEY, ticker TEXT NOT NULL, "
            "date TEXT NOT NULL, pct_change REAL NOT NULL, market_pct_change REAL, "
            "sector_pct_change REAL, threshold_pct REAL NOT NULL, status TEXT NOT NULL, "
            "summary TEXT, primary_driver TEXT, sources_consulted TEXT, error TEXT, "
            "explained_at TEXT, UNIQUE (ticker, date))"
        )
        conn.execute(
            "INSERT INTO movements (ticker, date, pct_change, threshold_pct, status) "
            "VALUES ('NVDA', '2026-03-03', 4.2, 2.0, 'pending')"
        )

    repo = Repository(path)

    migrated = repo.get_movement("NVDA", date(2026, 3, 3))
    assert migrated.failed_attempts == 0
    assert migrated.total_cost_usd == 0.0


def test_ticker_summaries_count_moves_by_status_at_the_current_threshold(repo):
    repo.upsert_company(CompanyProfile("NVDA", "NVIDIA", "Technology", "Semiconductors"))
    repo.upsert_company(CompanyProfile("AMD", "AMD Inc", "Technology", "Semiconductors"))
    repo.set_coverage("NVDA", date(2026, 3, 1), date(2026, 3, 20))
    explained = repo.upsert_movement("NVDA", move(3, 4.2), None, None, 2.0)
    repo.save_explanation(explained, explanation(news("https://a")))
    failed = repo.upsert_movement("NVDA", move(4, -5.0), None, None, 2.0)
    repo.mark_failed(failed, "boom")
    repo.upsert_movement("NVDA", move(5, 2.5), None, None, 2.0)  # pending
    repo.upsert_movement("NVDA", move(6, 1.0), None, None, 1.0)  # below current threshold

    summaries = {s.ticker: s for s in repo.list_ticker_summaries(min_abs_pct=2.0)}

    nvda = summaries["NVDA"]
    assert (nvda.name, nvda.cached_from, nvda.cached_to) == (
        "NVIDIA",
        date(2026, 3, 1),
        date(2026, 3, 20),
    )
    assert (nvda.movements, nvda.explained, nvda.pending, nvda.failed) == (3, 1, 1, 1)
    assert nvda.last_explained_at is not None
    amd = summaries["AMD"]
    assert (amd.movements, amd.cached_from, amd.last_explained_at) == (0, None, None)


def test_ticker_summaries_exclude_benchmarks_without_a_company_profile(repo):
    repo.set_coverage("SPY", date(2026, 3, 1), date(2026, 3, 20))

    assert repo.list_ticker_summaries(min_abs_pct=2.0) == []


# --- full-text search over explained moves ----------------------------------------------


def explained(repo, ticker: str, day: int, summary: str, title: str) -> int:
    movement_id = repo.upsert_movement(ticker, move(day, 4.0), None, None, 2.0)
    item = EvidenceItem(SourceType.NEWS, "exa", f"https://{ticker}/{day}", title)
    repo.save_explanation(
        movement_id,
        Explanation(
            summary,
            PrimaryDriver.MACRO,
            [RankedEvidence(1, 0.9, Category.MACRO, "why", item)],
            ["exa"],
        ),
    )
    return movement_id


def test_search_finds_moves_by_summary_or_evidence_best_match_first(repo):
    explained(repo, "NVDA", 3, "Export controls on AI chips hit chipmakers.", "Commerce rule")
    explained(repo, "JPM", 4, "Banks fell after the Fed signalled more rate hikes.", "Fed minutes")
    explained(repo, "AMD", 5, "Chip stocks slid.", "New export controls tighten AI chip sales")

    hits = repo.search_movements("export controls chips", limit=5)

    assert [m.ticker for m in hits][:2] in (["NVDA", "AMD"], ["AMD", "NVDA"])
    assert "JPM" not in [m.ticker for m in hits]
    assert repo.search_movements("rate hikes", limit=5)[0].ticker == "JPM"


def test_search_ignores_punctuation_and_query_syntax(repo):
    explained(repo, "NVDA", 3, "Export controls hit chipmakers.", "Commerce rule")

    assert repo.search_movements('export" OR (controls* AND', limit=5)[0].ticker == "NVDA"
    assert repo.search_movements("?!", limit=5) == []


def test_re_explaining_a_move_replaces_its_search_entry(repo):
    movement_id = explained(repo, "NVDA", 3, "Export controls hit chipmakers.", "Commerce rule")

    repo.save_explanation(movement_id, Explanation("Earnings beat.", PrimaryDriver.COMPANY, [], []))

    assert repo.search_movements("export", limit=5) == []
    assert repo.search_movements("earnings", limit=5)[0].id == movement_id


def test_existing_explanations_are_indexed_when_an_older_database_is_opened(tmp_path):
    import sqlite3

    path = tmp_path / "t.db"
    repo = Repository(path)
    explained(repo, "NVDA", 3, "Export controls hit chipmakers.", "Commerce rule")
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE movement_search")  # as created by a version without search

    assert Repository(path).search_movements("export", limit=5)[0].ticker == "NVDA"


def test_question_words_like_caused_do_not_match_every_rationale(repo):
    explained(repo, "NVDA", 3, "An SEC probe hit the stock.", "SEC probe")
    explained(repo, "KO", 4, "Coca-Cola beat estimates.", "Earnings beat")  # rationale "why"

    hits = repo.search_movements("Which moves were caused by an SEC probe?", limit=5)

    assert [m.ticker for m in hits] == ["NVDA"]
