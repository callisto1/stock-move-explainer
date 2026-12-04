# Stock Move Explainer

Give it a ticker and it finds the days the stock made a large move, then explains each one
with ranked evidence: company news, competitor and industry news, macro and political events,
how the market and sector moved that day, and the views of specialist models. Everything is
stored in SQLite, so each move is investigated (and paid for) once. Later requests, including
chat, build on what has already been found.

| Brief | Where |
|---|---|
| 1. Ticker → historical prices | `prices.py`: yfinance, adjusted daily bars, cached in SQLite |
| 2. Define and detect major moves | `movements.py`: close-to-close change ≥ `MOVE_THRESHOLD_PCT` (2%), with market and sector context |
| 3. News: company, industry, macro | `explainer/` agent using `signals/`: Exa news search, market/sector comparison, specialist models. Evidence is categorised and ranked |
| 4a. Stock and news data, with filters | `GET /tickers/{ticker}` |
| 4b. Chat | `POST /chat`, with sessions and checked citations, plus a web UI at `/` |

## Run it

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env        # set OPENROUTER_API_KEY and EXA_API_KEY
uv run uvicorn stock_explainer.main:app
```

Then open <http://127.0.0.1:8000/>. Three panels:

* **Stored tickers**, with how many of their moves are explained, being investigated, not
  investigated yet, or failed. Fetching a ticker returns within seconds: prices are fetched
  and the moves listed straight away, and investigations run in the background.
* **Moves** of the selected ticker, newest first: date, change, how the market and sector
  moved, the main driver and the summary. Click a move to see its ranked sources (linked
  articles, market data, specialist views), why each one matters, and what the
  investigation cost. Moves being investigated show a spinner and fill in as they finish.
* **Usage** (top bar): what this app has spent on model calls, with input, cached and output
  tokens broken down by model, activity, ticker and day, plus your OpenRouter balance.
* **Chat** about the stored findings, with sources under each answer. Chats are saved:
  **History** lists them, reopening one redraws its answers and sources from the database
  (no model call), and a reload brings back the chat and ticker you had open.

Alternatively, `uv run python scripts/demo.py NVDA --lookback 30` prints the moves with their
top evidence and asks the chat endpoint two questions in the terminal. Interactive API docs
are at <http://127.0.0.1:8000/docs>.

Each fetch investigates at most `MAX_MOVES_EXPLAINED` (10) moves, largest first, a few in
parallel; the UI offers "Investigate the rest" for any left over. An investigation costs
about $0.05–0.10 (NVDA's 18 moves over 30 days came to roughly $1.50; KO's 9 moves over 180
days to $0.62). Once moves are explained, viewing them and asking about them makes no
investigation calls.

### Example requests

```bash
# Tickers already stored, with their cached range and move counts (reads the database only)
curl -s "http://127.0.0.1:8000/tickers"

# Prices, moves and explanations for the last 30 days
curl -s "http://127.0.0.1:8000/tickers/NVDA?lookback_days=30"

# An explicit window, falls only, oldest first, without the daily prices
curl -s "http://127.0.0.1:8000/tickers/NVDA?start=2026-11-01&end=2026-11-30&direction=down&sort=date_asc&include_prices=false"

# Only moves driven by macro news, keeping macro evidence scoring at least 0.7
curl -s "http://127.0.0.1:8000/tickers/NVDA?lookback_days=30&driver=macro&category=macro&min_relevance=0.7&include_prices=false"

# Re-investigate the moves in a window, replacing stored explanations
curl -s -X POST "http://127.0.0.1:8000/tickers/NVDA/refresh?start=2026-11-16&end=2026-11-16"

# Ask a question (starts a new chat session)
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What was the biggest NVDA move recently, and why?", "ticker": "NVDA"}'

# Follow up in the same session, using the session_id from the previous answer
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Was that mostly company news or the wider market?", "session_id": "<session_id>"}'
```

Add `| python3 -m json.tool` to any of these to pretty-print the JSON.

## Tests

```bash
uv run pytest        # every external service is faked; no keys needed
uv run ruff check .
RUN_LIVE_TESTS=1 uv run pytest tests/test_live.py -s   # one real run, keys from .env
```

## API

### `GET /tickers/{ticker}`

Prices, large moves and their explanations for a window. Moves that are not explained yet are
explained during the request, largest first, at most `MAX_MOVES_EXPLAINED` per request.

| Parameter | Meaning |
|---|---|
| `lookback_days` | Window length back from `end` (default 90) |
| `start`, `end` | Explicit window, `YYYY-MM-DD`, instead of `lookback_days` |
| `direction` | Only rises (`up`) or only falls (`down`); leave out for both |
| `sort` | `date_desc` (newest first, default) or `date_asc` |
| `driver` | Moves whose primary driver is `company`, `industry`, `macro` or `unclear` |
| `category` | Evidence in this category; moves with none are left out |
| `min_relevance` | Evidence scoring at least this (0–1); moves with none are left out |
| `include_prices` | Include daily prices (default `true`) |

The response has the same shape every time; `counts` always describes the moves returned.

```json
{
  "ticker": "NVDA", "company_name": "NVIDIA Corporation", "sector": "Technology", "industry": "Semiconductors",
  "window": {"start": "2026-11-04", "end": "2026-12-04"},
  "threshold_pct": 2.0,
  "counts": {"trading_days": 22, "movements": 18, "explained": 17, "pending": 1, "failed": 0},
  "prices": [{"date": "2026-11-04", "open": 0, "high": 0, "low": 0, "close": 0, "volume": 0}],
  "movements": [{
    "date": "2026-11-16", "pct_change": -4.12, "direction": "down",
    "market_pct_change": -1.91, "sector_pct_change": -3.2,
    "status": "explained", "error": null, "failed_attempts": 0,
    "explanation": {
      "summary": "…", "primary_driver": "industry",
      "sources_consulted": ["market_context", "exa", "specialist:semis_analyst"],
      "evidence": [{
        "rank": 1, "relevance_score": 0.75, "category": "industry", "rationale": "…",
        "source": {"type": "news", "name": "exa", "title": "…", "uri": "https://…",
                   "published_at": "2026-11-16", "excerpt": "…"}
      }]
    }
  }]
}
```

* `status`: `explained`; `pending` (no explanation yet); or `failed`, with the reason in
  `error`. `investigating` is true while an investigation of the move is running, and
  `pending_reason` says why a pending move has none: `not_started` (over the per-request
  cap) or `session_open` (today's move, investigated after the close). A failed move is retried by later requests until it has failed
  `MAX_EXPLAIN_ATTEMPTS` times (3); after that only `refresh` tries again.
* `explanation.usage` is what the investigation cost (tokens, cached tokens, dollars as
  reported by OpenRouter); `total_cost_usd` adds up every attempt, failed ones and
  refreshes included. The ticker list and report also show totals.
* `rank` 1 is the most relevant evidence. `source.type` is `news`, `market_data`,
  `document` or `model_analysis` (a specialist model's opinion).

### `GET /tickers`

Every ticker already stored: company, cached price range, move counts by status (at the
current threshold) and when a move was last explained. Reads the database only; nothing is
fetched or explained. The UI's ticker list uses it.

### `GET /tickers/{ticker}/moves`

Every stored move for a ticker with its explanation, from the database only: it never
fetches prices or starts an investigation, so it is safe to poll. Takes the same
`direction`, `driver`, `category`, `min_relevance` and `sort` parameters. 404 if the ticker was never
fetched.

### `POST /tickers/{ticker}/investigate`

Fetches prices and records the window's moves (same window parameters as the GET), then
investigates the moves that need it **in the background** and returns `202` at once. Poll
`/moves` to watch them fill in. `force=true` also redoes explained moves and moves whose
retries are used up. This is what the UI's Fetch button calls; `GET /tickers/{ticker}`
still investigates within the request, for API clients that want one blocking call.

### `POST /tickers/{ticker}/refresh`

Re-explains every move in the window (same window parameters), for example after adding a
signal source. If re-explaining fails, the previous explanation is kept and `error` is set.

### `POST /chat`

`{"message": "Why did NVDA drop on Nov 20?", "ticker": "NVDA", "session_id": null}` returns
`{"session_id", "answer", "citations": [{"ticker", "date", "rank", "category", "title",
"uri", "source_type"}], "model", "usage"}`. Send `session_id` back to continue.

Chat answers **only from stored data, with one model call per question**. Code first picks
the relevant stored moves and evidence from SQLite: the focused ticker, tickers named in the
question (by symbol or company name), or for questions about no ticker, a full-text search
over move summaries and evidence. The model then answers once, citing evidence labels from
that context; citations that do not match stored evidence are dropped. Chat never starts an
investigation: if a ticker is not stored or a move is not explained yet, the answer says so.
A typical question costs about $0.01–0.03. Chat has its own model (`CHAT_MODEL`, an OpenAI
model by default), separate from the Claude model that investigates moves.

### Saved chats

* `GET /chat/sessions`: saved chats, most recently active first, each titled by its first
  question.
* `GET /chat/sessions/{id}`: a chat's messages; each answer keeps the citations, model and
  cost it had when it was given. Reads the database only.
* `DELETE /chat/sessions/{id}`: deletes a chat (`204`).

### `GET /usage`

Every model call is written to a ledger (time, activity, ticker, provider, model, input /
cached / output tokens, and the dollar cost OpenRouter reports), including calls made by
failed investigations and specialists. This endpoint returns the totals, breakdowns by
activity (`investigation`, `chat`), model, ticker and day, and the OpenRouter account's
balance (`total_credits_usd`, `total_usage_usd`, `remaining_usd`, cached for a minute;
`account_error` explains a failed lookup). The balance is account-wide and OpenRouter
updates it about 30 seconds after a call; the ledger is this app's own record. On a live
check the two agreed to within $0.000001.

### Errors

`{"error": {"code", "message"}}`: `invalid_ticker` (400), `ticker_not_found` and
`chat_session_not_found` (404), `invalid_request` (422), `chat_failed` (502).

## How it works

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes each component, the data model, and
step-by-step sequence diagrams for `GET /tickers/{ticker}` and `POST /tickers/{ticker}/refresh`.

```
GET /tickers/NVDA
  ├─ PriceService ── yfinance, adjusted daily bars, cached by date range
  ├─ detect_moves ── |close-to-close change| ≥ MOVE_THRESHOLD_PCT
  └─ each unexplained move, largest first, a few in parallel:
       ExplainerAgent ── tool loop on Claude via OpenRouter
         ├─ pushed:     market_context (stock vs SPY and its sector ETF that day)
         ├─ searchable: search_news (Exa, dated news), search_web (OpenRouter web search),
         │              consult_<specialist> (other models)
         └─ submit_findings ─► checked and ranked in code ─► stored
```

**Major moves.** A move is a day whose close-to-close change, on split- and dividend-adjusted
prices, is at least `MOVE_THRESHOLD_PCT`. The threshold is backend configuration, not an API
parameter: the service owns the definition, so every client sees the same moves. Each move
also records how SPY and the sector ETF (e.g. XLK) moved that day; a stock moving with its
sector or the market points to an industry or macro cause.

**Signal sources** (`signals/`) are the extension point. A source either pushes evidence
before the agent starts (`collect`) or offers tools the agent may call (`tools`). All evidence
becomes an `EvidenceItem`, so ranking, storage and the API do not change when one is added.
For example, PDFs in a bucket would be a `DocumentStoreSource` offering
`search_documents(query, start_date, end_date)` and returning `DOCUMENT` evidence with URIs
like `s3://bucket/report.pdf#page=4`; register it in `signals/registry.py` and add it to
`SIGNAL_SOURCES`.

**Models** are all reached through OpenRouter, so one key covers Claude (investigations),
OpenAI (chat and web search) and any other model a specialist names. The agent and chat use a
small provider interface (`llm/`): start a conversation with tools, step it, return tool
results. `OpenRouterProvider` implements it, replays assistant messages unchanged, turns on
prompt caching for Claude models and retries transient failures with backoff. Another
provider would be one adapter implementing the same interface.

**News** comes from two tools the agent chooses between: `search_news` (Exa, which filters by
publish date) and `search_web` (OpenRouter's web search tool, one search of five results per
call, about $0.01, with no date filter).

**Specialist models** (`specialists.yaml`) are other models the orchestrator consults, each a
`consult_<name>` tool for the tickers or sectors it covers, with its own `model` (any model
OpenRouter serves, including fine-tunes). One ships: a
semiconductor analyst. Their answers are opinions, so they are labelled `model_analysis`,
URLs they mention are never treated as sources, they cannot call tools, and a failing one
does not stop the investigation.

**Trust.** The agent ends with `submit_findings`: a summary, a primary driver, and evidence
references with a category, a relevance score and a rationale. Code rejects an empty or
truncated submission and asks again. It keeps only references to evidence the agent was
actually shown, so made-up articles never reach a response. It then ranks by score (not list
order), removes duplicates and keeps the top 10.

**Cost control.** Every model call records its tokens and cost (OpenRouter reports the dollar
amount), metered per investigation and per chat answer and stored with each move. Claude
calls use prompt caching: each agent turn re-reads earlier turns at about a tenth of the
input price, and tool definitions are identical across moves so they are cached too.
Measured on the same two NVDA moves, caching cut the cost of an investigation by 20–30%;
most of the remaining cost is the model's output.

**Storage and caching.** SQLite holds prices with the range already fetched, moves, evidence
(unique by URI, shared across moves), the ranked links between them, and chat history.
Today's bar (by the New York date) is always fetched again. New price segments overlap the
cache by a week; if overlapping adjusted closes differ (a split or dividend re-based the
history), the whole range is fetched again so old and new prices are never mixed. A move
being explained is reserved, so concurrent requests never pay for it twice.

## Configuration

Environment variables or `.env` (see `.env.example`):

| Variable | Default |
|---|---|
| `OPENROUTER_API_KEY` | required |
| `EXA_API_KEY` | for the Exa news source; without it only web search finds news |
| `ORCHESTRATOR_MODEL` / `ORCHESTRATOR_EFFORT` | `anthropic/claude-opus-5.5` / `medium` |
| `MAX_AGENT_TURNS` | `12` model turns per investigation before it is marked failed |
| `CHAT_MODEL` | `openai/gpt-6.2-sol` |
| `WEB_SEARCH_MODEL` / `WEB_SEARCH_MAX_RESULTS` | `openai/gpt-6.2-sol` / `5` |
| `EXA_RESULTS_PER_QUERY` | `6` |
| `MOVE_THRESHOLD_PCT` | `2.0` |
| `DEFAULT_LOOKBACK_DAYS` / `MAX_LOOKBACK_DAYS` | `90` / `730` |
| `MAX_MOVES_EXPLAINED` / `EXPLAIN_CONCURRENCY` / `MAX_EXPLAIN_ATTEMPTS` | `10` / `3` / `3` |
| `SIGNAL_SOURCES` | `market_context,exa,web_search,specialists` |
| `SPECIALISTS_FILE` / `SPECIALIST_TIMEOUT_SECONDS` | `specialists.yaml` / `90` |
| `DATABASE_PATH` | `data/stock_explainer.db` |

## Decisions and trade-offs

* **Two ways to investigate.** `GET /tickers/{ticker}` investigates within the request, so
  an API client gets everything in one blocking call; `POST /investigate` runs the same work
  on a background thread pool and returns at once, which the UI uses. Background work lives
  in the server process: a restart cancels queued investigations (the moves stay
  `pending`, and the next fetch picks them up). A job queue would make it survive restarts
  and scale across processes.
* **Own tool loop over a provider interface,** not a hosted agent or MCP server: it runs
  locally, works with any tool-calling model, and every external service can be faked in
  tests. A signal source could later be wrapped as an MCP server without changing the core.
* **Final answers through a tool call** (`submit_findings`, `submit_answer`) instead of a
  model-specific structured-output mode, so the same code works with any tool-calling model;
  code validates the arguments either way.
* **Two news sources.** Exa filters by publish date, which matters for older moves
  (NewsAPI's free tier only goes back a month); OpenRouter web search reaches the wider web
  (company releases, regulators) but has no date filter. Each web search is capped at one
  search and five results: without limits a single call searched seven times, read whole
  pages and cost $0.17 instead of $0.01.
* **OpenRouter for every model call:** one key and one bill, any model per role, and the
  usage ledger can show dollars for every call because OpenRouter reports them.
* **SQLite and synchronous code:** enough for one process; FastAPI runs sync handlers in a
  thread pool and the repository opens a connection per operation.

## Assumptions

* Daily, close-to-close moves on adjusted prices.
* News from the move date and a few days before is what matters; after-hours news shows up
  in the next day's move.
* A stored explanation stays valid until someone calls `refresh`.

## Limitations and next steps

* Explanations come from a model reading search results. Citations are checked, but the
  reasoning can still be wrong; an evaluation set of moves with known causes is the next
  thing to build.
* No authentication or rate limiting, and background work runs in one process. See
  [Scaling](docs/ARCHITECTURE.md#scaling) for what breaks with hundreds of users and what
  to change.
* Long documents (10-Ks, earnings call transcripts) are not a signal source yet. A
  document-store source using PageIndex-style tree search would let the agent cite pages of
  filings next to news.
* Specialist answers are stored only when the agent cites them; otherwise the consultation
  appears only in `sources_consulted`.
* One sector ETF per sector, no peer group yet; a fixed threshold rather than one scaled to
  each stock's volatility; a re-base under 0.1% (a tiny dividend) is not detected.
