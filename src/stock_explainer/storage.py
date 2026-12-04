"""SQLite persistence for prices, moves, evidence and chat history."""

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from stock_explainer.domain import (
    Category,
    ChatMessage,
    ChatSessionSummary,
    CompanyProfile,
    DetectedMove,
    EvidenceItem,
    Explanation,
    Movement,
    MovementStatus,
    PriceBar,
    PrimaryDriver,
    RankedEvidence,
    SourceType,
    TickerSummary,
    UsageSummary,
    UsageTotals,
)
from stock_explainer.llm.usage import ModelCall, Usage

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    ticker TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    sector TEXT,
    industry TEXT
);

CREATE TABLE IF NOT EXISTS prices (
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume INTEGER NOT NULL,
    PRIMARY KEY (ticker, date)
);

-- The single contiguous date range already fetched for a ticker.
CREATE TABLE IF NOT EXISTS price_coverage (
    ticker TEXT PRIMARY KEY,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS movements (
    id INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    pct_change REAL NOT NULL,
    market_pct_change REAL,
    sector_pct_change REAL,
    threshold_pct REAL NOT NULL,
    status TEXT NOT NULL,
    summary TEXT,
    primary_driver TEXT,
    sources_consulted TEXT,
    error TEXT,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    explanation_usage TEXT,
    total_cost_usd REAL NOT NULL DEFAULT 0,
    explained_at TEXT,
    UNIQUE (ticker, date)
);

CREATE TABLE IF NOT EXISTS evidence_items (
    id INTEGER PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_name TEXT NOT NULL,
    uri TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    published_at TEXT,
    excerpt TEXT,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS movement_evidence (
    movement_id INTEGER NOT NULL REFERENCES movements(id) ON DELETE CASCADE,
    evidence_id INTEGER NOT NULL REFERENCES evidence_items(id),
    rank INTEGER NOT NULL,
    relevance_score REAL NOT NULL,
    category TEXT NOT NULL,
    rationale TEXT NOT NULL,
    PRIMARY KEY (movement_id, evidence_id)
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    title TEXT,
    updated_at TEXT
);

-- One row per message. Assistant rows keep the citations, usage and model of the answer,
-- so a reopened chat shows exactly what was answered without calling a model again.
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations TEXT,
    usage TEXT,
    model TEXT,
    created_at TEXT
);

-- One row per model call: the ledger behind GET /usage.
CREATE TABLE IF NOT EXISTS model_calls (
    id INTEGER PRIMARY KEY,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    ticker TEXT,
    provider TEXT,
    model TEXT,
    input_tokens INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL
);
CREATE INDEX IF NOT EXISTS model_calls_at ON model_calls (at);

-- Full-text index over each explained move: its summary and its evidence. Used by chat
-- to find moves relevant to a question without calling a model.
CREATE VIRTUAL TABLE IF NOT EXISTS movement_search USING fts5(
    content,
    movement_id UNINDEXED,
    tokenize = 'porter unicode61'
);
"""


_SEARCH_STOPWORDS = {
    "the",
    "and",
    "for",
    "why",
    "what",
    "was",
    "were",
    "did",
    "does",
    "has",
    "have",
    "how",
    "which",
    "when",
    "who",
    "with",
    "about",
    "this",
    "that",
    "are",
    "its",
    "it",
    "of",
    "on",
    "in",
    "to",
    "a",
    "is",
    "be",
    "by",
    "or",
    "an",
    "at",
    "as",
    "do",
    "so",
    "me",
    "my",
    "stock",
    "stocks",
    "move",
    "moves",
    "moved",
    "recently",
    "today",
    # Words that describe the question rather than its subject ("what caused ...").
    *["cause", "caused", "causes", "driven", "drove", "drive", "reason", "reasons"],
    *["explain", "explained", "behind", "news", "happened", "happen", "after", "because"],
    "due",
}

# Columns added after the first release, per table, in the order they were added.
COLUMNS_ADDED_LATER = {
    "movements": [
        ("failed_attempts", "INTEGER NOT NULL DEFAULT 0"),
        ("explanation_usage", "TEXT"),
        ("total_cost_usd", "REAL NOT NULL DEFAULT 0"),
    ],
    "chat_sessions": [("title", "TEXT"), ("updated_at", "TEXT")],
    "chat_messages": [
        ("citations", "TEXT"),
        ("usage", "TEXT"),
        ("model", "TEXT"),
        ("created_at", "TEXT"),
    ],
}

FOCUS_PREFIX = "[Ticker in focus: "
CHAT_TITLE_LENGTH = 80


def _chat_title(question: str) -> str:
    """A session's title: its first question, without the focus marker, shortened."""
    text = question
    if text.startswith(FOCUS_PREFIX) and "\n" in text:
        text = text.split("\n", 1)[1]
    text = " ".join(text.split())
    return text if len(text) <= CHAT_TITLE_LENGTH else text[: CHAT_TITLE_LENGTH - 1] + "…"


def _usage_to_json(usage: Usage | None) -> str | None:
    return json.dumps(asdict(usage)) if usage is not None else None


def _usage_from_json(raw: str | None) -> Usage | None:
    return Usage(**json.loads(raw)) if raw else None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Repository:
    """Thin data-access layer. Opens a short-lived connection per operation, so one
    instance is safe to share across FastAPI's worker threads."""

    def __init__(self, database_path: Path | str):
        self._database_path = str(database_path)
        Path(self._database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            self._migrate(conn)

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Brings databases created by earlier versions up to the current schema."""
        for table, added in COLUMNS_ADDED_LATER.items():
            columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, definition in added:
                if name not in columns:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
        # Chats saved before titles existed are titled by their first question.
        untitled = conn.execute("SELECT id, created_at FROM chat_sessions WHERE title IS NULL")
        for row in untitled.fetchall():
            first = conn.execute(
                "SELECT content FROM chat_messages WHERE session_id = ? AND role = 'user' "
                "ORDER BY id LIMIT 1",
                (row["id"],),
            ).fetchone()
            title = _chat_title(json.loads(first["content"])) if first else "Untitled chat"
            conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = COALESCE(updated_at, ?) "
                "WHERE id = ?",
                (title, row["created_at"], row["id"]),
            )
        indexed = conn.execute("SELECT COUNT(*) FROM movement_search").fetchone()[0]
        if indexed == 0:
            explained = conn.execute(
                "SELECT id FROM movements WHERE status = ?", (MovementStatus.EXPLAINED.value,)
            ).fetchall()
            for row in explained:
                Repository._index_movement(conn, row["id"])

    @staticmethod
    def _index_movement(conn: sqlite3.Connection, movement_id: int) -> None:
        conn.execute("DELETE FROM movement_search WHERE movement_id = ?", (movement_id,))
        movement = conn.execute(
            "SELECT ticker, summary FROM movements WHERE id = ?", (movement_id,)
        ).fetchone()
        evidence = conn.execute(
            "SELECT e.title, e.excerpt, me.rationale FROM movement_evidence me "
            "JOIN evidence_items e ON e.id = me.evidence_id WHERE me.movement_id = ?",
            (movement_id,),
        ).fetchall()
        parts = [movement["ticker"], movement["summary"] or ""]
        for row in evidence:
            parts.extend(part for part in (row["title"], row["rationale"], row["excerpt"]) if part)
        conn.execute(
            "INSERT INTO movement_search (content, movement_id) VALUES (?, ?)",
            ("\n".join(parts), movement_id),
        )

    def search_movements(self, query: str, limit: int) -> list[Movement]:
        """Explained moves whose summary or evidence matches the query's words, best first.
        The query is reduced to plain words, so user input cannot inject FTS syntax."""
        words = [w for w in re.findall(r"[A-Za-z0-9]+", query.lower()) if len(w) > 1]
        words = [w for w in words if w not in _SEARCH_STOPWORDS]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
        with self._connect() as conn:
            ids = [
                row["movement_id"]
                for row in conn.execute(
                    "SELECT movement_id FROM movement_search WHERE movement_search MATCH ? "
                    "ORDER BY bm25(movement_search) LIMIT ?",
                    (match, limit),
                )
            ]
            rows = (
                {
                    row["id"]: row
                    for row in conn.execute(
                        f"SELECT * FROM movements WHERE id IN ({','.join('?' * len(ids))})", ids
                    )
                }
                if ids
                else {}
            )
            return [self._movement_from_row(conn, rows[i]) for i in ids if i in rows]

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._database_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:  # commits on success, rolls back on error
                yield conn
        finally:
            conn.close()

    # --- companies -------------------------------------------------------------

    def upsert_company(self, profile: CompanyProfile) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO companies (ticker, name, sector, industry) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(ticker) DO UPDATE SET name = excluded.name, "
                "sector = excluded.sector, industry = excluded.industry",
                (profile.ticker, profile.name, profile.sector, profile.industry),
            )

    def list_ticker_summaries(self, min_abs_pct: float) -> list[TickerSummary]:
        """Every ticker that has been requested (benchmarks like SPY have no company row),
        most recently explained first. Moves below `min_abs_pct` are not counted."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT c.ticker, c.name, c.sector, pc.start_date, pc.end_date, "
                "COUNT(m.id) AS movements, "
                "COALESCE(SUM(m.status = 'explained'), 0) AS explained, "
                "COALESCE(SUM(m.status = 'pending'), 0) AS pending, "
                "COALESCE(SUM(m.status = 'failed'), 0) AS failed, "
                "MAX(m.explained_at) AS last_explained_at, "
                "COALESCE(SUM(m.total_cost_usd), 0) AS total_cost_usd "
                "FROM companies c "
                "LEFT JOIN price_coverage pc ON pc.ticker = c.ticker "
                "LEFT JOIN movements m ON m.ticker = c.ticker AND ABS(m.pct_change) >= ? "
                "GROUP BY c.ticker "
                "ORDER BY last_explained_at IS NULL, last_explained_at DESC, c.ticker",
                (min_abs_pct,),
            ).fetchall()
        return [
            TickerSummary(
                ticker=r["ticker"],
                name=r["name"],
                sector=r["sector"],
                cached_from=date.fromisoformat(r["start_date"]) if r["start_date"] else None,
                cached_to=date.fromisoformat(r["end_date"]) if r["end_date"] else None,
                movements=r["movements"],
                explained=r["explained"],
                pending=r["pending"],
                failed=r["failed"],
                last_explained_at=r["last_explained_at"],
                total_cost_usd=r["total_cost_usd"],
            )
            for r in rows
        ]

    def get_company(self, ticker: str) -> CompanyProfile | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM companies WHERE ticker = ?", (ticker,)).fetchone()
        if row is None:
            return None
        return CompanyProfile(row["ticker"], row["name"], row["sector"], row["industry"])

    # --- prices ----------------------------------------------------------------

    def upsert_prices(self, ticker: str, bars: list[PriceBar]) -> None:
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO prices (ticker, date, open, high, low, close, volume) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (ticker, b.date.isoformat(), b.open, b.high, b.low, b.close, b.volume)
                    for b in bars
                ],
            )

    def get_prices(self, ticker: str, start: date, end: date) -> list[PriceBar]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM prices WHERE ticker = ? AND date BETWEEN ? AND ? ORDER BY date",
                (ticker, start.isoformat(), end.isoformat()),
            ).fetchall()
        return [
            PriceBar(
                date.fromisoformat(r["date"]),
                r["open"],
                r["high"],
                r["low"],
                r["close"],
                r["volume"],
            )
            for r in rows
        ]

    def replace_prices(self, ticker: str, bars: list[PriceBar]) -> None:
        """Swaps all of a ticker's prices in one transaction and drops its coverage."""
        with self._connect() as conn:
            conn.execute("DELETE FROM prices WHERE ticker = ?", (ticker,))
            conn.execute("DELETE FROM price_coverage WHERE ticker = ?", (ticker,))
            conn.executemany(
                "INSERT INTO prices (ticker, date, open, high, low, close, volume) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (ticker, b.date.isoformat(), b.open, b.high, b.low, b.close, b.volume)
                    for b in bars
                ],
            )

    def get_coverage(self, ticker: str) -> tuple[date, date] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT start_date, end_date FROM price_coverage WHERE ticker = ?", (ticker,)
            ).fetchone()
        if row is None:
            return None
        return date.fromisoformat(row["start_date"]), date.fromisoformat(row["end_date"])

    def set_coverage(self, ticker: str, start: date, end: date) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO price_coverage (ticker, start_date, end_date) "
                "VALUES (?, ?, ?)",
                (ticker, start.isoformat(), end.isoformat()),
            )

    # --- movements -------------------------------------------------------------

    def upsert_movement(
        self,
        ticker: str,
        move: DetectedMove,
        market_pct_change: float | None,
        sector_pct_change: float | None,
        threshold_pct: float,
    ) -> int:
        """Records a detected move. An existing row keeps its explanation."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO movements (ticker, date, pct_change, market_pct_change, "
                "sector_pct_change, threshold_pct, status) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(ticker, date) DO UPDATE SET pct_change = excluded.pct_change, "
                "market_pct_change = excluded.market_pct_change, "
                "sector_pct_change = excluded.sector_pct_change, "
                "threshold_pct = excluded.threshold_pct",
                (
                    ticker,
                    move.date.isoformat(),
                    move.pct_change,
                    market_pct_change,
                    sector_pct_change,
                    threshold_pct,
                    MovementStatus.PENDING.value,
                ),
            )
            row = conn.execute(
                "SELECT id FROM movements WHERE ticker = ? AND date = ?",
                (ticker, move.date.isoformat()),
            ).fetchone()
        return int(row["id"])

    def list_movements(
        self, ticker: str, start: date, end: date, min_abs_pct: float
    ) -> list[Movement]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM movements WHERE ticker = ? AND date BETWEEN ? AND ? "
                "AND ABS(pct_change) >= ? ORDER BY date",
                (ticker, start.isoformat(), end.isoformat(), min_abs_pct),
            ).fetchall()
            return [self._movement_from_row(conn, row) for row in rows]

    def get_movement(self, ticker: str, day: date) -> Movement | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM movements WHERE ticker = ? AND date = ?",
                (ticker, day.isoformat()),
            ).fetchone()
            return self._movement_from_row(conn, row) if row else None

    def save_explanation(self, movement_id: int, explanation: Explanation) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM movement_evidence WHERE movement_id = ?", (movement_id,))
            for ranked in explanation.evidence:
                evidence_id = self._upsert_evidence_item(conn, ranked.item)
                conn.execute(
                    "INSERT OR REPLACE INTO movement_evidence (movement_id, evidence_id, rank, "
                    "relevance_score, category, rationale) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        movement_id,
                        evidence_id,
                        ranked.rank,
                        ranked.relevance_score,
                        ranked.category.value,
                        ranked.rationale,
                    ),
                )
            cost = explanation.usage.cost_usd if explanation.usage else None
            conn.execute(
                "UPDATE movements SET status = ?, summary = ?, primary_driver = ?, "
                "sources_consulted = ?, error = NULL, failed_attempts = 0, explained_at = ?, "
                "explanation_usage = ?, total_cost_usd = total_cost_usd + ? WHERE id = ?",
                (
                    MovementStatus.EXPLAINED.value,
                    explanation.summary,
                    explanation.primary_driver.value,
                    json.dumps(explanation.sources_consulted),
                    _now(),
                    _usage_to_json(explanation.usage),
                    cost or 0.0,
                    movement_id,
                ),
            )
            self._index_movement(conn, movement_id)

    def mark_failed(self, movement_id: int, error: str, cost_usd: float | None = None) -> None:
        """Records a failed attempt and what it cost. A move that already has an explanation
        keeps it."""
        with self._connect() as conn:
            # A failed re-explanation keeps the previous explanation; only the error is new.
            conn.execute(
                "UPDATE movements SET status = CASE WHEN status = ? THEN status ELSE ? END, "
                "error = ?, failed_attempts = failed_attempts + 1, "
                "total_cost_usd = total_cost_usd + ? WHERE id = ?",
                (
                    MovementStatus.EXPLAINED.value,
                    MovementStatus.FAILED.value,
                    error,
                    cost_usd or 0.0,
                    movement_id,
                ),
            )

    @staticmethod
    def _upsert_evidence_item(conn: sqlite3.Connection, item: EvidenceItem) -> int:
        conn.execute(
            "INSERT INTO evidence_items (source_type, source_name, uri, title, published_at, "
            "excerpt, metadata) VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(uri) DO UPDATE SET title = excluded.title, "
            "published_at = COALESCE(excluded.published_at, evidence_items.published_at), "
            "excerpt = COALESCE(excluded.excerpt, evidence_items.excerpt), "
            "metadata = excluded.metadata",
            (
                item.source_type.value,
                item.source_name,
                item.uri,
                item.title,
                item.published_at,
                item.excerpt,
                json.dumps(item.metadata, sort_keys=True),
            ),
        )
        row = conn.execute("SELECT id FROM evidence_items WHERE uri = ?", (item.uri,)).fetchone()
        return int(row["id"])

    @staticmethod
    def _movement_from_row(conn: sqlite3.Connection, row: sqlite3.Row) -> Movement:
        status = MovementStatus(row["status"])
        explanation = None
        if status is MovementStatus.EXPLAINED:
            evidence_rows = conn.execute(
                "SELECT me.*, e.source_type, e.source_name, e.uri, e.title, e.published_at, "
                "e.excerpt, e.metadata FROM movement_evidence me "
                "JOIN evidence_items e ON e.id = me.evidence_id "
                "WHERE me.movement_id = ? ORDER BY me.rank",
                (row["id"],),
            ).fetchall()
            explanation = Explanation(
                summary=row["summary"],
                primary_driver=PrimaryDriver(row["primary_driver"]),
                evidence=[_ranked_evidence_from_row(r) for r in evidence_rows],
                sources_consulted=json.loads(row["sources_consulted"] or "[]"),
                usage=_usage_from_json(row["explanation_usage"]),
            )
        return Movement(
            id=row["id"],
            ticker=row["ticker"],
            date=date.fromisoformat(row["date"]),
            pct_change=row["pct_change"],
            market_pct_change=row["market_pct_change"],
            sector_pct_change=row["sector_pct_change"],
            threshold_pct=row["threshold_pct"],
            status=status,
            explanation=explanation,
            error=row["error"],
            failed_attempts=row["failed_attempts"],
            total_cost_usd=row["total_cost_usd"],
        )

    # --- model call ledger -----------------------------------------------------

    def record_model_calls(self, calls: list[ModelCall], kind: str, ticker: str | None) -> None:
        if not calls:
            return
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO model_calls (at, kind, ticker, provider, model, input_tokens, "
                "cached_input_tokens, cache_write_tokens, output_tokens, cost_usd) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        c.at,
                        kind,
                        ticker,
                        c.provider,
                        c.model,
                        c.usage.input_tokens,
                        c.usage.cached_input_tokens,
                        c.usage.cache_write_tokens,
                        c.usage.output_tokens,
                        c.usage.cost_usd,
                    )
                    for c in calls
                ],
            )

    def usage_summary(self, days: int = 30) -> UsageSummary:
        totals_sql = (
            "COUNT(*) AS calls, COALESCE(SUM(input_tokens), 0) AS input_tokens, "
            "COALESCE(SUM(cached_input_tokens), 0) AS cached_input_tokens, "
            "COALESCE(SUM(output_tokens), 0) AS output_tokens, "
            "COALESCE(SUM(cost_usd), 0) AS cost_usd"
        )

        def grouped(conn: sqlite3.Connection, column: str, limit: int) -> list[UsageTotals]:
            rows = conn.execute(
                f"SELECT {column} AS key, {totals_sql} FROM model_calls "
                f"WHERE {column} IS NOT NULL GROUP BY key "
                "ORDER BY cost_usd DESC, calls DESC, key LIMIT ?",
                (limit,),
            ).fetchall()
            return [_usage_totals(r) for r in rows]

        with self._connect() as conn:
            overall = conn.execute(f"SELECT NULL AS key, {totals_sql} FROM model_calls").fetchone()
            by_day = [
                _usage_totals(r)
                for r in conn.execute(
                    f"SELECT substr(at, 1, 10) AS key, {totals_sql} FROM model_calls "
                    "GROUP BY key ORDER BY key DESC LIMIT ?",
                    (days,),
                ).fetchall()
            ]
            first = conn.execute("SELECT MIN(at) AS first FROM model_calls").fetchone()
            return UsageSummary(
                totals=_usage_totals(overall),
                by_kind=grouped(conn, "kind", 10),
                by_model=grouped(conn, "model", 20),
                by_ticker=grouped(conn, "ticker", 50),
                by_day=by_day,
                first_call_at=first["first"],
            )

    # --- chat ------------------------------------------------------------------

    def create_chat_session(self, session_id: str, title: str) -> None:
        now = _now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_sessions (id, created_at, title, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, now, _chat_title(title), now),
            )

    def chat_session_exists(self, session_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
        return row is not None

    def append_chat_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        citations: list[dict[str, Any]],
        usage: Usage | None,
        model: str,
    ) -> None:
        now = _now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_messages (session_id, role, content, created_at) "
                "VALUES (?, 'user', ?, ?)",
                (session_id, json.dumps(question), now),
            )
            conn.execute(
                "INSERT INTO chat_messages (session_id, role, content, citations, usage, model, "
                "created_at) VALUES (?, 'assistant', ?, ?, ?, ?, ?)",
                (
                    session_id,
                    json.dumps(answer),
                    json.dumps(citations),
                    _usage_to_json(usage),
                    model,
                    now,
                ),
            )
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, session_id))

    def get_chat_messages(self, session_id: str) -> list[ChatMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
        return [
            ChatMessage(
                role=r["role"],
                content=json.loads(r["content"]),
                citations=json.loads(r["citations"]) if r["citations"] else [],
                usage=_usage_from_json(r["usage"]),
                model=r["model"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def list_chat_sessions(self, limit: int) -> list[ChatSessionSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT s.id, s.title, s.created_at, COALESCE(s.updated_at, s.created_at) "
                "AS updated_at, COUNT(m.id) AS messages FROM chat_sessions s "
                "LEFT JOIN chat_messages m ON m.session_id = s.id "
                "GROUP BY s.id ORDER BY updated_at DESC, s.id LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            ChatSessionSummary(
                id=r["id"],
                title=r["title"] or "Untitled chat",
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                messages=r["messages"],
            )
            for r in rows
        ]

    def delete_chat_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            deleted = conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
        return deleted.rowcount > 0


def _usage_totals(row: sqlite3.Row) -> UsageTotals:
    return UsageTotals(
        key=row["key"],
        calls=row["calls"],
        input_tokens=row["input_tokens"],
        cached_input_tokens=row["cached_input_tokens"],
        output_tokens=row["output_tokens"],
        cost_usd=round(row["cost_usd"], 8),
    )


def _ranked_evidence_from_row(row: sqlite3.Row) -> RankedEvidence:
    return RankedEvidence(
        rank=row["rank"],
        relevance_score=row["relevance_score"],
        category=Category(row["category"]),
        rationale=row["rationale"],
        item=EvidenceItem(
            source_type=SourceType(row["source_type"]),
            source_name=row["source_name"],
            uri=row["uri"],
            title=row["title"],
            published_at=row["published_at"],
            excerpt=row["excerpt"],
            metadata=json.loads(row["metadata"]),
        ),
    )
