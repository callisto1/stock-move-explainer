# Architecture

This document describes the parts of the service, what each one owns, and how a request moves
through them. The [README](../README.md) covers setup and the API contract.

## Components

```mermaid
flowchart TB
    client(["Clients: web UI at /, curl, demo script, /docs"])

    api["HTTP API · api/<br/>validation, filters, error envelope<br/>serves the web UI"]

    subgraph services["Services"]
        direction LR
        reports["ReportService<br/>detect, select, claim, explain"]
        chat["ChatService<br/>retrieval + one model call"]
        prices["PriceService<br/>range-aware price cache"]
        usage["UsageService<br/>call ledger + account balance"]
    end

    agent["ExplainerAgent + EvidenceLedger<br/>tool loop, citation check, ranking"]

    subgraph plugins["Pluggable"]
        direction LR
        subgraph signals["Signal sources"]
            direction TB
            market["market_context (pushed)"]
            exa["Exa news (search_news)"]
            spec["Specialists (consult_*)"]
            web["Web search (search_web)"]
        end
        subgraph providers["Model provider"]
            direction TB
            orouter["OpenRouterProvider<br/>chat completions, web search, retries"]
        end
    end

    repo["Repository · storage.py"]
    db[("SQLite")]

    subgraph external["External services"]
        direction LR
        yf["yfinance"]
        exaapi["Exa API"]
        orapi["OpenRouter API<br/>Claude, OpenAI and other models"]
    end

    client --> api
    api --> reports
    api --> chat
    api --> usage
    reports --> prices
    reports -->|one move at a time| agent
    agent --> signals
    agent --> providers
    chat -->|chat model, OpenAI by default| providers
    spec -.->|complete_json| providers
    web -.->|search_web| providers
    usage --> repo
    usage -.->|balance| orapi
    reports --> repo
    chat --> repo
    prices --> repo
    repo --> db
    prices --> yf
    exa --> exaapi
    orouter --> orapi
```

| Component | Owns | Talks to |
|---|---|---|
| **Web UI** (`web/`) | One static page (HTML, CSS, JavaScript; no build step) served at `/`. Lists stored tickers (`GET /tickers`); fetches a ticker with `POST /tickers/{ticker}/investigate` and polls `GET /tickers/{ticker}/moves` while investigations run; chats (`POST /chat`) with saved history (`/chat/sessions`); shows spend (`GET /usage`). Model output is HTML-escaped before display and only `http(s)` links are clickable. | HTTP API |
| **HTTP API** (`api/`) | Routes, parameter validation, the window (`lookback_days` or `start`/`end`), filters, the response models and the `{"error": …}` envelope. No business logic. | `ReportService`, `ChatService` |
| **ReportService** (`reports.py`) | Three entry points: `build_report` investigates within the request (`GET /tickers/{ticker}`), `start_investigation` hands the same work to a background thread pool and returns at once (`POST /investigate`), and `stored_report` reads the database only (`GET /moves`). It tracks which moves are being investigated, so clients can show progress. One ticker report: fetch prices, detect moves, record them with market and sector context, choose which moves to explain, reserve them, run the agent for each in a thread pool, store results. | `PriceService`, `detect_moves`, `ExplainerAgent`, `Repository` |
| **PriceService** (`prices.py`) | Daily bars and company profiles. Keeps one contiguous cached date range per ticker, fetches only the missing edges (with a week of overlap), refetches everything if the provider re-based adjusted prices, and always refetches today's bar. | yfinance, `Repository` |
| **detect_moves** (`movements.py`) | The definition of a major move: close-to-close change of at least `MOVE_THRESHOLD_PCT`. Pure function. | none |
| **ExplainerAgent** (`explainer/agent.py`) | Investigating one move: collects pushed evidence, offers the sources' tools to the model, runs the tool loop, validates `submit_findings`. | Signal sources, `ModelProvider`, ledger |
| **EvidenceLedger / rank_findings** (`explainer/ledger.py`) | The trust boundary. Gives every piece of evidence the agent sees an id (`E1`, `E2`, …), resolves the agent's citations against it, drops anything it never saw, ranks by score, caps at 10. | none |
| **Signal sources** (`signals/`) | Everything that can explain a move. Each one either pushes evidence before the agent starts (`collect`) or offers tools during the run (`tools`). All of them produce `EvidenceItem`s. Today: `market_context` (pushed), `search_news` (Exa), `search_web` (OpenRouter web search), `consult_<name>` (specialist models). | Exa, OpenRouter |
| **Model provider** (`llm/`) | A provider-neutral interface (`ModelProvider`, `Conversation`: start with system prompt, messages and tools, then `step()`, `add_tool_results()`, `add_user_message()`; `complete_json()` for one-shot answers). `OpenRouterProvider` is the one implementation: OpenAI-compatible chat completions, prompt caching for Claude models, retries with backoff, `search_web()`, and usage recording for every call. | OpenRouter |
| **ChatService** (`chat.py`, `chat_context.py`) | Questions about stored data, answered with one model call on its own model (`CHAT_MODEL`, an OpenAI model by default). Retrieval happens in code: the focused or mentioned tickers' stored moves and top evidence, or a full-text search when no ticker is named. Evidence is labelled `C1`, `C2`, … and the model cites labels through `submit_answer`; code maps them back to stored evidence. Never starts an investigation. | `Repository`, `ModelProvider` |
| **UsageService** (`usage_report.py`) | The usage report: totals and breakdowns from the `model_calls` ledger, plus the OpenRouter account balance (`OpenRouterAccount`, cached for a minute). | `Repository`, OpenRouter |
| **Repository** (`storage.py`) | All SQL. Opens a short-lived connection per operation, so one instance is safe across FastAPI's worker threads. Migrates older databases on start. | SQLite |
| **Settings** (`config.py`) | Every tunable value, read from environment variables or `.env`. The move threshold lives here on purpose, not in the API. | none |

### Wiring

`api/app.py:build_services` builds everything once at start-up: the repository, the price
service, the orchestrator and chat providers, the signal sources (specialists get their own
providers through a factory; web search gets its own small model), the agent, the report,
chat and usage services, and logs which model each role uses. Tests build the same objects with fakes
(`tests/fakes.py`), which is why no test needs a network or a key.

Read-only endpoints never fetch prices or call a model: `GET /tickers` (a summary of every
stored ticker), `GET /tickers/{ticker}/moves`, `GET /chat/sessions[/{id}]` and `GET /usage`
(which also reads the cached OpenRouter balance). Only `GET /tickers/{ticker}`,
`POST /investigate`, `POST /refresh` and `POST /chat` can spend money.

## Extension points

### Signal sources

```mermaid
classDiagram
    class SignalSource {
        +name: str
        +collect(move) list~EvidenceItem~
        +tools(move) list~AgentTool~
    }
    class AgentTool {
        +spec: ToolSpec
        +handler(arguments) list~EvidenceItem~
    }
    class EvidenceItem {
        +source_type: news | market_data | document | model_analysis
        +source_name: str
        +uri: str
        +title: str
        +published_at: str
        +excerpt: str
        +metadata: dict
    }
    SignalSource <|-- MarketContextSource : pushed
    SignalSource <|-- ExaNewsSource : search_news
    SignalSource <|-- SpecialistSource : consult_name
    SignalSource <|-- WebSearchSource : search_web
    SignalSource <|-- DocumentStoreSource : future, e.g. PDFs in a bucket
    SignalSource ..> AgentTool : offers
    AgentTool ..> EvidenceItem : returns
    SignalSource ..> EvidenceItem : collects
```

A source can push evidence (cheap, always relevant, like the market comparison) or offer tools
(query-driven, like news search), or both. A tool is a definition plus a handler that returns
evidence; the agent registers whatever comes back in the ledger and shows it to the model with
ids. The two news tools complement each other: `search_news` (Exa) filters by publish date;
`search_web` (one small OpenRouter request using its web search tool, limited to one search
and five results, about $0.01) covers the wider web but has no date filter.

Adding a source means writing the class, adding a branch in `signals/registry.py` and adding
its name to `SIGNAL_SOURCES`. Nothing downstream changes, because ranking, storage and the API
only see `EvidenceItem`s.

### Model provider

The agent, chat and specialists only use `ModelProvider` and the `Conversation` it returns.
`OpenRouterProvider` maps them onto OpenRouter's OpenAI-compatible chat completions:

| Neutral type | OpenRouter |
|---|---|
| `ToolSpec` | `{"type": "function", "function": {"name", "description", "parameters"}}` |
| `StopReason.TOOL_USE` / `END` / `TRUNCATED` / `REFUSAL` | `finish_reason` `tool_calls` / `stop` / `length` / `content_filter` |
| `ToolResult(is_error=True)` | `{"role": "tool", "content": "ERROR: …"}` |
| Replayed history | the assistant message exactly as returned (keeps `reasoning_details`) |
| Usage | `usage.prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`, `cost` |
| Failures | 408, 429, 5xx and 402 "in-flight" retried up to 4 times with backoff, honouring `Retry-After` |

Every model is addressed by its OpenRouter id (`ORCHESTRATOR_MODEL`, `CHAT_MODEL`,
`WEB_SEARCH_MODEL`, a specialist's `model`). Another provider would be one module implementing
`ModelProvider` plus a choice in `build_provider`; nothing else would change.

## Data model

```mermaid
erDiagram
    companies {
        TEXT ticker PK
        TEXT name
        TEXT sector
        TEXT industry
    }
    prices {
        TEXT ticker PK
        TEXT date PK
        REAL open
        REAL high
        REAL low
        REAL close
        INTEGER volume
    }
    price_coverage {
        TEXT ticker PK
        TEXT start_date
        TEXT end_date
    }
    movements {
        INTEGER id PK
        TEXT ticker
        TEXT date
        REAL pct_change
        REAL market_pct_change
        REAL sector_pct_change
        REAL threshold_pct
        TEXT status
        TEXT summary
        TEXT primary_driver
        TEXT sources_consulted
        TEXT error
        INTEGER failed_attempts
        TEXT explained_at
        TEXT explanation_usage
        REAL total_cost_usd
    }
    movement_search {
        TEXT content
        INTEGER movement_id
    }
    evidence_items {
        INTEGER id PK
        TEXT source_type
        TEXT source_name
        TEXT uri UK
        TEXT title
        TEXT published_at
        TEXT excerpt
        TEXT metadata
    }
    movement_evidence {
        INTEGER movement_id PK, FK
        INTEGER evidence_id PK, FK
        INTEGER rank
        REAL relevance_score
        TEXT category
        TEXT rationale
    }
    chat_sessions {
        TEXT id PK
        TEXT title
        TEXT created_at
        TEXT updated_at
    }
    chat_messages {
        INTEGER id PK
        TEXT session_id FK
        TEXT role
        TEXT content
        TEXT citations
        TEXT usage
        TEXT model
        TEXT created_at
    }
    companies ||--o{ prices : "has"
    companies ||--o| price_coverage : "cached range"
    companies ||--o{ movements : "has"
    movements ||--o{ movement_evidence : "ranked by"
    evidence_items ||--o{ movement_evidence : "cited in"
    chat_sessions ||--o{ chat_messages : "contains"
    movements ||--o| movement_search : "indexed as"
    model_calls {
        INTEGER id PK
        TEXT at
        TEXT kind
        TEXT ticker
        TEXT provider
        TEXT model
        INTEGER input_tokens
        INTEGER cached_input_tokens
        INTEGER cache_write_tokens
        INTEGER output_tokens
        REAL cost_usd
    }
```

* `movements` is unique per `(ticker, date)`. Its `status` moves through
  `pending → explained` or `pending → failed`. A failed move goes back to `explained` on a
  later success. A failed refresh of an `explained` move keeps it `explained` and only sets
  `error`.
* `evidence_items` is unique by `uri`, so an article cited by several moves (or tickers) is
  stored once. The ranking belongs to the link (`movement_evidence`), not to the article.
* `price_coverage` is one contiguous range per ticker, ending yesterday at the latest, so
  today's bar is always fetched again.
* `model_calls` is the ledger behind `GET /usage`: one row per model call with its activity
  (`investigation` or `chat`), ticker, provider, model, tokens and reported cost. Calls are
  collected by a per-thread `UsageMeter` around each investigation and chat answer and
  written whether the work succeeds or fails.
* `movement_search` is an FTS5 full-text index over each explained move's summary and
  evidence, rebuilt for a move whenever it is (re-)explained and backfilled when an older
  database is opened. Chat uses it for questions that name no ticker.
* `explanation_usage` holds the tokens and cost of the investigation behind the current
  explanation; `total_cost_usd` accumulates every attempt.
* Chat stores each turn: the user's question and the answer, with the answer's citations,
  model and cost, so a reopened chat shows exactly what was answered without a model call.
  Sessions have a title (the first question) and a last-updated time. The retrieved context
  is not stored; it is rebuilt for every new question.

## Request flows

### `GET /tickers/{ticker}`

```mermaid
sequenceDiagram
    autonumber
    actor C as Client
    participant API as HTTP API
    participant RS as ReportService
    participant PS as PriceService
    participant YF as yfinance
    participant DB as Repository / SQLite
    participant AG as ExplainerAgent
    participant SRC as Signal sources
    participant LLM as OpenRouter
    participant EXA as Exa

    C->>API: GET /tickers/NVDA?lookback_days=30&category=macro
    API->>API: validate ticker and window
    Note right of API: invalid -> 400 or 422 error envelope
    API->>RS: build_report(NVDA, start, end)

    RS->>PS: get_company(NVDA)
    PS->>DB: get_company
    alt not cached
        PS->>YF: fetch_profile
        Note right of PS: unknown ticker -> 404 ticker_not_found
        PS->>DB: upsert_company
    end

    RS->>PS: get_bars(NVDA, start - 7d, end)
    PS->>DB: get_coverage
    alt part of the window is not cached (always true for today)
        PS->>YF: fetch missing segments, overlapping the cache by a week
        alt overlapping adjusted closes differ (split or dividend)
            PS->>YF: fetch the whole range
            PS->>DB: replace_prices (one transaction)
        else consistent
            PS->>DB: upsert_prices
        end
        PS->>DB: set_coverage (up to yesterday)
    end
    PS->>DB: get_prices
    PS-->>RS: bars, plus the previous close

    RS->>RS: detect_moves(bars, MOVE_THRESHOLD_PCT)
    RS->>PS: daily_changes(SPY) and daily_changes(sector ETF)
    Note right of PS: same cache path, a failure only drops the context
    RS->>DB: upsert_movement for each move
    RS->>DB: list_movements
    RS->>RS: select moves before today that are pending, or failed fewer than<br/>MAX_EXPLAIN_ATTEMPTS times, largest first, cap at MAX_MOVES_EXPLAINED
    RS->>RS: claim them (moves another request is explaining are skipped)

    par each claimed move, up to EXPLAIN_CONCURRENCY at once
        RS->>AG: explain(move context)
        AG->>SRC: collect()
        SRC-->>AG: market_context evidence (ids E1…)
        AG->>LLM: brief + tools (search_news, search_web, consult_*, submit_findings)
        loop until submit_findings or MAX_AGENT_TURNS
            LLM-->>AG: tool calls
            alt search_news
                AG->>EXA: search(query, date range)
                EXA-->>AG: articles, registered as evidence
            else search_web
                AG->>LLM: one web search request (small model)
                LLM-->>AG: cited pages, registered as evidence
            else consult_<specialist>
                AG->>LLM: specialist prompt (complete_json)
                LLM-->>AG: assessment, as model_analysis evidence
            end
            AG->>LLM: tool results with evidence ids
        end
        LLM-->>AG: submit_findings(summary, driver, evidence refs)
        AG->>AG: reject empty or truncated submission (asks again)<br/>drop refs it never showed, rank by score, top 10
        alt explained
            AG-->>RS: Explanation
            RS->>DB: save_explanation (status explained, failed_attempts 0)
        else error (provider, refusal, no submission)
            AG-->>RS: error
            RS->>DB: mark_failed (failed_attempts + 1)
        end
        RS->>DB: record_model_calls (every call's tokens and cost, success or failure)
    end
    RS->>RS: release claims

    RS->>DB: list_movements (with ranked evidence)
    RS-->>API: TickerReport
    API->>API: apply filters (direction, driver, category, min_relevance), sort, build counts
    API-->>C: 200 TickerReport JSON
```

On a repeat request for the same window every move is already `explained`, so the selection
step finds nothing to do: no model, Exa or web search calls, only a quick price check
against yfinance.

### `POST /tickers/{ticker}/refresh`

Refresh goes through the same code with one flag (`force=True`). The selection step takes every
move before today, whatever its status, so already explained moves and moves that used up their
retry budget are investigated again.

```mermaid
sequenceDiagram
    autonumber
    actor C as Client
    participant API as HTTP API
    participant RS as ReportService
    participant PS as PriceService
    participant DB as Repository / SQLite
    participant AG as ExplainerAgent
    participant LLM as OpenRouter + Exa

    C->>API: POST /tickers/NVDA/refresh?start=2026-11-16&end=2026-11-16
    API->>API: validate ticker and window
    API->>RS: refresh(NVDA, start, end)

    RS->>PS: get_company, get_bars, benchmark changes
    Note right of PS: identical to GET, mostly served from the cache
    RS->>DB: upsert_movement for each move, then list_movements
    RS->>RS: select every move before today, whatever its status<br/>largest first, cap at MAX_MOVES_EXPLAINED
    RS->>RS: claim them (moves already in flight are skipped)

    par each claimed move, up to EXPLAIN_CONCURRENCY at once
        RS->>AG: explain(move context)
        AG->>LLM: same investigation as GET (sources, tools, submit_findings)
        LLM-->>AG: findings
        alt success
            AG-->>RS: new Explanation
            RS->>DB: save_explanation: replace evidence links,<br/>status explained, error cleared, failed_attempts 0
        else failure
            AG-->>RS: error
            RS->>DB: mark_failed: a move that was explained stays explained<br/>with its old evidence, only error is set
        end
    end
    RS->>RS: release claims

    RS->>DB: list_movements
    RS-->>API: TickerReport
    API-->>C: 200 TickerReport JSON (all moves, no filters, no prices)
```

### `POST /tickers/{ticker}/investigate` (background)

The same preparation as the GET (company, prices, benchmarks, record and select moves, claim
them), but each claimed move is submitted to a long-lived thread pool and the endpoint
returns `202` straight away with the moves marked `investigating`. The UI then polls
`GET /tickers/{ticker}/moves`, which reads SQLite only, every few seconds until no move is
investigating. Claims are released as each investigation finishes. Shutting the server down
cancels queued investigations; their moves stay `pending`.

Refresh is the only way to replace an explanation, and the only way to retry a move that
failed `MAX_EXPLAIN_ATTEMPTS` times. Evidence items stay in `evidence_items` even when a refresh
stops citing them, because other moves may still cite them.

## Concurrency and failure handling

| Situation | What happens |
|---|---|
| Several moves to explain | A thread pool runs up to `EXPLAIN_CONCURRENCY` agents at once. |
| Two requests for the same ticker at once | Moves are claimed in an in-process set; the second request skips claimed moves and shows them as `pending`. Separate server processes do not share claims. |
| Rate limit, provider error, OpenRouter "credit held by in-flight requests" | `OpenRouterProvider` retries up to 4 attempts with exponential backoff, honouring `Retry-After`. |
| A tool fails (Exa or web search down, specialist times out) | The agent returns an error tool result to the model and the investigation continues. |
| A pushed source fails | It is skipped; the move is explained without it. |
| The agent never submits, or the model refuses | The move is marked `failed`; GET retries it until `MAX_EXPLAIN_ATTEMPTS`. |
| Benchmark (SPY, sector ETF) unavailable | The move is recorded without that context. |
| Chat model fails or returns nothing | `502 chat_failed`; no session or history is written for that turn. |

## Scaling

The service is built for one process and a handful of users. This section covers what holds
up with hundreds of users, what breaks first, and what to change.

### What scales already

* **Investigation cost grows with distinct moves, not users.** Each (ticker, day) is
  investigated once and stored; the hundredth person looking at NVDA pays nothing, so the
  cost per user falls as usage concentrates on popular tickers.
* **Reads are cheap.** The moves view, ticker list, usage report and reopened chats are
  SQLite reads with no model calls, and safe to poll.
* **Chat is one model call per question** (about $0.01–0.03), with retrieval done in code.

### What breaks first

| Order | Limit | Effect at hundreds of users |
|---|---|---|
| 1 | No users or accounts | Every chat is visible in everyone's History; anyone can start paid investigations; no per-user or daily spend cap (the `model_calls` ledger has the data, nothing enforces it). |
| 2 | Background work in one process | `EXPLAIN_CONCURRENCY` (3) investigations at a time, roughly 250–300 moves an hour; a backlog builds, a restart drops queued work, and the in-flight guard is per process, so several server processes would investigate the same move twice. |
| 3 | SQLite | One writer at a time: many concurrent investigations and chats writing risk "database is locked" errors. |
| 4 | Blocking `GET /tickers/{ticker}` | Holds a server thread for minutes; a few at once can starve FastAPI's thread pool and stall every request. |
| 5 | External limits | OpenRouter rate limits and credit reservation for in-flight requests; Exa rate limits; yfinance is unofficial and gets throttled or blocked at volume. |
| 6 | Polling | Each open page polls every 3 seconds while investigations run; fine for hundreds, wasteful beyond. |

### What to change, in order

1. **Accounts:** per-user chat history; per-user and global daily spend caps checked against
   the ledger before an investigation or chat starts; rate limits on both.
2. **Postgres and a job queue** (a Postgres-backed queue or Redis) with separate worker
   processes. Claiming a move becomes one atomic update
   (`UPDATE movements SET status = 'investigating' WHERE id = ? AND status = 'pending'`), so
   any number of workers can run without duplicate work, and queued work survives restarts.
3. **Retire the blocking GET** in favour of the queued `POST /investigate`, and replace
   polling with server-sent events.
4. **Paid data sources:** a market-data feed instead of yfinance; higher OpenRouter and Exa
   limits.
5. **Share work across tickers and users:** explain a market-wide day (S&P 500 moved as much
   as the stock) once and reuse it for every ticker that moved with it; investigate popular
   tickers after the close, before anyone asks.

None of this changes the core design (signal sources, the evidence ledger and ranking, cached
explanations, retrieval-based chat); it is infrastructure underneath it.
