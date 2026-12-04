# Stock Move Explainer

Given a ticker, this service finds the days the stock made a large move and explains each one
with ranked evidence: company news, competitor and industry news, macro and political events,
how the market and sector moved that day, and the views of specialist models. Explanations
are stored in SQLite, so every move is investigated once and later queries, including the
chat endpoint, build on what has already been found.

## The brief, mapped

| Requirement | Where |
|---|---|
| 1. Ticker → historical prices | `prices.py`: yfinance, adjusted daily bars, cached in SQLite |
| 2. Define and detect major moves | `movements.py`: close-to-close ≥ `MOVE_THRESHOLD_PCT` (2%), plus market and sector context |
| 3. Relevant news: company, industry, macro | `explainer/` agent with `signals/`: Exa news search, market/sector comparison, specialist models; each piece of evidence is categorised `company`, `industry` or `macro` and ranked |
| 4a. Endpoint for all stock and news data, with filters | `GET /tickers/{ticker}` (window, direction, driver, category, relevance) |
| 4b. Usable chat endpoint | `POST /chat`, with sessions and citations checked against stored evidence |

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env        # then set OPENROUTER_API_KEY and EXA_API_KEY
uv run uvicorn stock_explainer.main:app
```

Then, in another terminal:

```bash
uv run python scripts/demo.py NVDA --lookback 30
```

Or open <http://127.0.0.1:8000/docs> for the interactive API docs.

The first request for a ticker explains each large move (several agent runs in parallel), so
it can take a few minutes. Repeating the request returns the stored results immediately.
For scale: explaining NVDA's 18 moves over 30 days took about two minutes and roughly $1.50
of OpenRouter credit with the default model.

## Tests

```bash
uv run pytest            # all external services are faked; no keys needed
uv run ruff check .
```

`tests/test_live.py` makes one real end-to-end call (yfinance, the configured model provider
and Exa). It is skipped unless `RUN_LIVE_TESTS=1`; it reads keys from `.env`.

## API

### `GET /tickers/{ticker}`

Prices, large moves and their explanations for a window. Moves without an explanation are
explained during the request (largest first, at most `MAX_MOVES_EXPLAINED` per request) and
cached.

| Query parameter  | Meaning                                                          |
|------------------|------------------------------------------------------------------|
| `lookback_days`  | Window length, counting back from `end`. Default 90.             |
| `start`, `end`   | Explicit window, `YYYY-MM-DD`. Use instead of `lookback_days`.   |
| `direction`      | `up`, `down` or `all` (default).                                 |
| `driver`         | Only moves whose primary driver is `company`, `industry`, `macro` or `unclear`. |
| `category`       | Only evidence in this category (`company`, `industry`, `macro`). |
| `min_relevance`  | Only evidence with at least this relevance score (0 to 1).       |
| `include_prices` | Include daily prices (default `true`).                           |

The response always has the same shape. Abridged:

```json
{
  "ticker": "NVDA", "company_name": "NVIDIA Corporation", "sector": "Technology", "industry": "Semiconductors",
  "window": {"start": "2026-11-04", "end": "2026-12-04"},
  "threshold_pct": 2.0,
  "counts": {"trading_days": 21, "movements": 6, "explained": 6, "pending": 0, "failed": 0},
  "prices": [{"date": "2026-11-04", "open": 0, "high": 0, "low": 0, "close": 0, "volume": 0}],
  "movements": [{
    "date": "2026-11-20", "pct_change": -4.12, "direction": "down",
    "market_pct_change": -1.6, "sector_pct_change": -2.3,
    "status": "explained", "error": null,
    "explanation": {
      "summary": "…", "primary_driver": "industry",
      "sources_consulted": ["market_context", "exa", "specialist:semis_analyst"],
      "evidence": [{
        "rank": 1, "relevance_score": 0.9, "category": "industry", "rationale": "…",
        "source": {"type": "news", "name": "exa", "title": "…", "uri": "https://…",
                   "published_at": "2026-11-20", "excerpt": "…"}
      }]
    }
  }]
}
```

`status` is `explained`, `pending` (not explained yet: over the per-request cap, or the
move is today's and the session may still be open) or `failed` (the error is in `error`;
it is retried on the next request). If re-explaining an already explained move fails, the
previous explanation is kept and `error` says what went wrong. Evidence `rank` 1 is
the most relevant. `source.type` is `news`, `market_data`, `document` or `model_analysis`.

### `POST /tickers/{ticker}/refresh`

Re-explains the moves in a window (same window parameters), replacing stored explanations.
Useful after enabling a new signal source.

### `POST /chat`

```json
{"message": "Why did NVDA drop on Nov 20?", "ticker": "NVDA", "session_id": null}
```

Returns `{"session_id": "…", "answer": "…", "citations": [{"ticker", "date", "rank",
"category", "title", "uri", "source_type"}]}`. Send the `session_id` back to continue the
conversation. The model answers through read-only tools over the database, and can run an
analysis for a ticker that has not been analysed yet. Citations are checked against the
stored evidence; anything that does not match is dropped.

### Errors

Every error has the shape `{"error": {"code": "…", "message": "…"}}`: `invalid_ticker`
(400), `ticker_not_found` and `chat_session_not_found` (404), `invalid_request` (422),
`chat_failed` (502).

## How it works

```
GET /tickers/NVDA
  └─ PriceService ──── yfinance (adjusted daily bars; cached in SQLite by date range)
  └─ detect_moves ──── |close-to-close change| ≥ MOVE_THRESHOLD_PCT
  └─ for each unexplained move (largest first, in parallel):
       ExplainerAgent (tool loop on any ModelProvider: OpenRouter by default, or Anthropic)
         ├─ pushed signals:     market_context (stock vs SPY and its sector ETF that day)
         ├─ searchable signals: search_news (Exa), consult_<specialist> (other models),
         │                      web_search (Anthropic server tool, Anthropic provider only)
         └─ submit_findings ─► ranked in code ─► stored
  └─ response (fixed shape, filters applied)
```

### Defining a major move

A move is a day whose close-to-close change, on split- and dividend-adjusted prices, is at
least `MOVE_THRESHOLD_PCT` (default 2%). The threshold is backend configuration, not an API
parameter: the service owns the definition, so every client sees the same set of moves.
Each move also records how SPY and the company's sector ETF (e.g. XLK) moved that day. A stock
that moved with its sector or the market points to an industry or macro cause.

### Signal sources (the extension point)

Everything that can explain a move is a `SignalSource` (`src/stock_explainer/signals/`):

* **Pushed**: `collect(move)` returns evidence before the agent starts (e.g. `market_context`).
* **Searchable**: `tools(move)` returns tools the agent may call (e.g. `search_news`).

Every piece of evidence becomes an `EvidenceItem` (type, source name, URI, title, date,
excerpt), so ranking, storage and the API do not change when a source is added. Sources are
switched on with `SIGNAL_SOURCES`.

**Example: PDFs in a bucket.** Write a `DocumentStoreSource` whose `tools()` returns a
`search_documents(query, start_date, end_date)` tool that queries an index of the PDFs and
returns `EvidenceItem(source_type=DOCUMENT, uri="s3://bucket/report.pdf#page=4", …)`. Register
it in `signals/registry.py` and add its name to `SIGNAL_SOURCES`.

### Model providers

The agent, chat and specialists talk to models through one small interface
(`src/stock_explainer/llm/`): start a conversation with tools, step it, feed tool results
back. Each adapter keeps the history in its own wire format, because providers need their
assistant messages replayed unchanged.

* `openrouter` (default): OpenAI-compatible chat completions; one key reaches many models.
  Transient failures (rate limits, provider errors, credit held by other in-flight
  requests) are retried with backoff.
* `anthropic`: the Messages API, with Anthropic's server-side refusal fallback and its
  built-in web search tool.

`LLM_PROVIDER` and `ORCHESTRATOR_MODEL` choose the orchestrator. Another provider (a
self-hosted fine-tune, for example) is one adapter module plus a branch in `build_provider`.

### Specialist models

`specialists.yaml` registers other models the orchestrator can consult. Each becomes a
`consult_<name>` tool, offered only for the tickers or sectors it covers, and each can name
its own `provider` and `model`. Through OpenRouter that can be any model it serves,
including your own fine-tunes. One example ships: a semiconductor analyst.

Specialists give opinions, not facts, so:
* when the agent cites one, it is stored as `model_analysis` evidence, clearly labelled in
  the response;
* URLs they mention are kept as unverified metadata, never turned into news evidence;
* they cannot call tools or other models (depth one), have a timeout, and a failure is
  reported to the orchestrator, which carries on without them.

### Ranking and trust

The agent finishes by calling a `submit_findings` tool: a summary, a primary driver,
and evidence references with a category, a 0–1 relevance score and a one-line rationale.
Code then:

* resolves each reference against what the agent was actually shown, and drops anything else,
  so made-up articles cannot appear in a response;
* ranks by score rather than trusting the list order, removes duplicates, keeps the top 10;
* sets the driver to `unclear` when no evidence survives.

### Storage

SQLite (`DATABASE_PATH`, default `data/stock_explainer.db`): prices with the date range
already fetched, moves, evidence items (unique by URI, shared across moves), the ranked links
between them, and chat history. Today's bar is always fetched again, because the trading
session may still be open; "today" is the New York date, whatever the server's timezone.
New price segments overlap the cache by a week; if the overlapping adjusted closes differ
(a split or dividend re-based the history), the ticker's whole range is fetched again so
old and new prices are never mixed. (A re-base smaller than 0.1%, such as a tiny dividend,
is below the check's tolerance and is not detected; its effect on daily changes is
negligible.)

## Configuration

All settings are environment variables (or `.env`); see `.env.example`.

| Variable               | Default                                        |
|------------------------|------------------------------------------------|
| `LLM_PROVIDER`         | `openrouter` (or `anthropic`)                  |
| `OPENROUTER_API_KEY`   | required with `openrouter`                     |
| `ANTHROPIC_API_KEY`    | required with `anthropic`                      |
| `EXA_API_KEY`          | needed for news with `openrouter`; without it the Exa source is skipped |
| `MOVE_THRESHOLD_PCT`   | `2.0`                                          |
| `DEFAULT_LOOKBACK_DAYS`/`MAX_LOOKBACK_DAYS` | `90` / `730`              |
| `MAX_MOVES_EXPLAINED`  | `10` per request                               |
| `EXPLAIN_CONCURRENCY`  | `3` moves explained in parallel                |
| `ORCHESTRATOR_MODEL`   | `anthropic/claude-opus-5.5` (OpenRouter) or `claude-opus-5-5` (Anthropic) |
| `ORCHESTRATOR_EFFORT`  | `medium` (`low`, `medium`, `high`)             |
| `SIGNAL_SOURCES`       | `market_context,exa,specialists` (add `web_search` with Anthropic) |
| `SPECIALISTS_FILE`     | `specialists.yaml`                             |

With the `anthropic` provider, calls use Anthropic's server-side refusal fallback
(`fallbacks: "default"`), so a declined request is retried on a fallback model.

## Decisions and trade-offs

* **Explaining during the GET request.** It keeps the API to one call, and the cache makes
  repeat calls instant, but the first call for a ticker is slow. With more time I would run
  explanations as background jobs and have the GET return `pending` moves straight away.
* **Our own tool loop over a provider interface, not a hosted agent or an MCP server.** It
  runs locally, works with any tool-calling model, and every external dependency can be
  faked in tests. Signal sources are plain Python classes behind an interface; wrapping one
  as an MCP server later would not change the core.
* **Final answers through a tool call** (`submit_findings`, `submit_answer`) rather than a
  provider-specific structured-output mode, so the same code works across providers; the
  code validates the arguments either way.
* **Exa for news.** It has real published-date filters, which matter for moves from months
  ago (NewsAPI's free tier only goes back a month). Anthropic's web search is available as a
  second source when using the Anthropic provider.
* **SQLite and synchronous code.** Enough for a single-process service; FastAPI runs the sync
  handlers in a thread pool and the repository opens a connection per operation.

## Assumptions

* Daily moves only (close to close), on adjusted prices so splits are not counted as moves.
* News from the move date and up to a few days before is relevant; after-hours news shows up
  in the next day's move.
* An explanation, once stored, stays valid until someone calls `refresh`.
* Today's move is shown but not explained until the next day, since the session may still be
  open.
* A failed explanation is retried on the next request.

## Limitations and next steps

* Explanations come from a model reading search results. Each one cites its evidence and
  the ranking drops anything the model was not shown, but the reasoning itself can still be
  wrong. An evaluation set of moves with known causes is the next thing I would build.
* No background jobs, authentication or rate limiting. Two simultaneous requests for the same
  ticker can explain the same move twice (no per-move lock).
* A `pending` move does not say why (over the per-request cap, or today's move).
* `category` and `min_relevance` filter the evidence inside each move; they do not remove
  moves or change `counts`.
* Specialist answers are stored only when the agent cites them; uncited consultations show
  up only in `sources_consulted`.
* A failed explanation is retried on every request for that window, so a persistent failure
  (e.g. no credits) costs one agent attempt per request. A retry budget per move would fix it.
* One sector ETF per sector; no peer group (e.g. "the other chip stocks") yet.
* A volatility-adjusted threshold (e.g. 2σ of the stock's own daily moves) would suit very
  volatile and very quiet stocks better than a fixed percentage.
