// Stock Move Explainer UI: stored tickers, the selected ticker's moves with their sources,
// and a chat over the stored findings. No framework and no build step; it talks to the same
// JSON API as any other client.

const $ = (id) => document.getElementById(id);
const POLL_MS = 3000;

// Chats are saved on the server. The open chat's id is remembered in the browser, so a
// reload reopens it (its messages are redrawn from storage, so nothing is hidden from view).
const SESSION_KEY = "stock-move-explainer.chat-session";
const FOCUS_KEY = "stock-move-explainer.ticker";
const state = {
  sessionId: localStorage.getItem(SESSION_KEY),
  focusTicker: null,
  direction: "both", // "both", "up" (gains) or "down" (drops)
  sort: "date_desc", // "date_desc" (newest first) or "date_asc"
  report: null,
  expanded: new Set(), // move dates whose sources are open
  pollTimer: null,
  sending: false,
};

// --- helpers ---------------------------------------------------------------------------

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function isWebLink(uri) {
  return /^https?:\/\//i.test(uri);
}

// Minimal, safe markdown: the text is escaped first, then **bold**, `code`, bullet lists
// and paragraphs are formatted. Model output never reaches the page as raw HTML.
function renderMarkdown(text) {
  const blocks = escapeHtml(text.trim()).split(/\n{2,}/);
  return blocks
    .map((block) => {
      const lines = block.split("\n");
      const inline = (s) =>
        s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`([^`]+)`/g, "<code>$1</code>");
      if (lines.every((l) => /^\s*[-*]\s+/.test(l))) {
        return `<ul>${lines.map((l) => `<li>${inline(l.replace(/^\s*[-*]\s+/, ""))}</li>`).join("")}</ul>`;
      }
      return `<p>${lines.map(inline).join("<br>")}</p>`;
    })
    .join("");
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const message = body?.error?.message || `Request failed (HTTP ${response.status})`;
    throw new Error(message);
  }
  return body;
}

function formatDate(iso, withWeekday = false) {
  if (!iso) return "–";
  return new Date(`${iso.slice(0, 10)}T12:00:00`).toLocaleDateString(undefined, {
    weekday: withWeekday ? "short" : undefined,
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function formatPct(value) {
  if (value === null || value === undefined) return "–";
  return `${value > 0 ? "+" : ""}${value.toFixed(2)}%`;
}

function formatCost(usd) {
  if (usd === null || usd === undefined) return "cost unknown";
  return usd > 0 && usd < 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(2)}`;
}

function formatTokens(n) {
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
}

function formatTimestamp(iso) {
  if (!iso) return "never";
  return new Date(iso).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function renderUsage(model, usage) {
  if (!usage) return "";
  const cached = usage.cached_input_tokens
    ? ` (${formatTokens(usage.cached_input_tokens)} cached)`
    : "";
  return `<div class="usage">${escapeHtml(model)} · ${formatTokens(usage.input_tokens)} in${cached}
    · ${formatTokens(usage.output_tokens)} out · ${formatCost(usage.cost_usd)}</div>`;
}

// Plain-language state of a move, shared by the moves list and the ticker cards.
function moveState(m) {
  if (m.investigating) return { key: "running", label: "Investigating…" };
  if (m.status === "explained") return { key: "done", label: "Explained" };
  if (m.status === "failed") return { key: "failed", label: "Investigation failed" };
  if (m.pending_reason === "session_open") {
    return { key: "today", label: "Today: investigated after the market closes" };
  }
  return { key: "waiting", label: "Not investigated yet" };
}

// --- stored tickers --------------------------------------------------------------------

async function loadTickers() {
  const list = $("ticker-list");
  try {
    const { tickers } = await api("/tickers");
    list.innerHTML = tickers.map(renderTicker).join("");
    $("ticker-empty").hidden = tickers.length > 0;
  } catch (error) {
    list.innerHTML = `<li class="error">${escapeHtml(error.message)}</li>`;
  }
}

function renderTicker(t) {
  const c = t.counts;
  const selected = t.ticker === state.focusTicker ? " focused" : "";
  // Moves being investigated are counted as pending (or failed, on a retry) by the API;
  // show them separately so "not investigated" means exactly that.
  const notStarted = Math.max(c.pending - c.investigating, 0);
  const chips = [
    `<span class="count">${c.movements} moves</span>`,
    c.explained ? `<span class="count ok">${c.explained} explained</span>` : "",
    c.investigating
      ? `<span class="count running"><span class="spinner"></span>${c.investigating} investigating</span>`
      : "",
    notStarted ? `<span class="count pending">${notStarted} not investigated</span>` : "",
    c.failed ? `<span class="count failed">${c.failed} failed</span>` : "",
  ].join("");
  return `
    <li>
      <button class="ticker-card${selected}" type="button" data-ticker="${escapeHtml(t.ticker)}">
        <div class="ticker-top">
          <span class="symbol">${escapeHtml(t.ticker)}</span>
          <span class="name">${escapeHtml(t.company_name)}</span>
        </div>
        <div class="range">Prices ${formatDate(t.cached_from)} – ${formatDate(t.cached_to)}</div>
        <div class="counts">${chips}</div>
        <div class="updated">Last explained ${formatTimestamp(t.last_explained_at)}${
          t.total_cost_usd > 0 ? ` · ${formatCost(t.total_cost_usd)} spent` : ""
        }</div>
      </button>
    </li>`;
}

async function fetchTicker(event) {
  event.preventDefault();
  const ticker = $("ticker-input").value.trim().toUpperCase();
  const lookback = $("lookback-input").value;
  if (!ticker) return;

  const status = $("add-status");
  const form = $("add-ticker");
  form.classList.add("busy");
  form.querySelectorAll("input, select, button").forEach((el) => (el.disabled = true));
  status.className = "status";
  status.textContent = `Fetching ${ticker} prices and finding large moves…`;

  try {
    // Returns as soon as prices are fetched and moves recorded; the investigations run in
    // the background and the moves panel fills in as each one finishes.
    const report = await api(
      `/tickers/${encodeURIComponent(ticker)}/investigate?lookback_days=${lookback}`,
      { method: "POST" },
    );
    const running = report.movements.filter((m) => m.investigating).length;
    status.textContent =
      `${report.ticker}: ${report.counts.movements} moves of ${report.threshold_pct}% or more. ` +
      (running ? `Investigating ${running} in the background.` : "Nothing new to investigate.");
    $("ticker-input").value = "";
    await selectTicker(report.ticker);
  } catch (error) {
    status.className = "status error";
    status.textContent = error.message;
  } finally {
    form.classList.remove("busy");
    form.querySelectorAll("input, select, button").forEach((el) => (el.disabled = false));
    loadTickers();
  }
}

// --- moves panel -----------------------------------------------------------------------

async function selectTicker(ticker) {
  if (ticker !== state.focusTicker) state.expanded.clear();
  setFocus(ticker);
  if (!ticker) {
    showMoves(null);
    return;
  }
  await loadMoves();
}

async function loadMoves() {
  const ticker = state.focusTicker;
  if (!ticker) return;
  try {
    const report = await api(`/tickers/${encodeURIComponent(ticker)}/moves`);
    if (ticker !== state.focusTicker) return; // the user moved on meanwhile
    showMoves(report);
  } catch (error) {
    showMoves(null, error.message);
  }
}

function showMoves(report, error) {
  state.report = report;
  updateSuggestions();
  $("moves-empty").hidden = Boolean(report);
  $("moves-view").hidden = !report;
  if (error) $("moves-empty").innerHTML = `<p class="error">${escapeHtml(error)}</p>`;
  if (!report) {
    stopPolling();
    return;
  }
  renderMoves();
  const running = report.movements.some((m) => m.investigating);
  if (running) startPolling();
  else stopPolling();
}

function renderMoves() {
  const report = state.report;
  const moves = [...report.movements]
    .filter((m) => state.direction === "both" || m.direction === state.direction)
    .sort((a, b) =>
      state.sort === "date_asc" ? a.date.localeCompare(b.date) : b.date.localeCompare(a.date),
    );
  const all = report.movements;
  const counts = {
    running: all.filter((m) => m.investigating).length,
    waiting: all.filter((m) => moveState(m).key === "waiting").length,
    failed: all.filter((m) => moveState(m).key === "failed").length,
  };

  $("moves-title").textContent = `${report.ticker} · ${report.company_name}`;
  // Moves explained before cost tracking existed have no recorded cost, so a zero total
  // means "not recorded" rather than free; leave it out.
  const spend = report.total_cost_usd > 0
    ? ` · ${formatCost(report.total_cost_usd)} spent investigating`
    : "";
  $("moves-subtitle").textContent =
    `${all.length} days moved ${report.threshold_pct}% or more since ` +
    `${formatDate(report.window.start)}${spend}`;

  const banner = $("moves-banner");
  if (counts.running) {
    banner.className = "banner running";
    banner.innerHTML = `<span class="spinner"></span>Investigating ${counts.running} ${
      counts.running === 1 ? "move" : "moves"
    }. Results appear here as each one finishes.`;
  } else if (counts.waiting) {
    banner.className = "banner";
    banner.innerHTML = `${counts.waiting} ${counts.waiting === 1 ? "move has" : "moves have"} not
      been investigated yet (each fetch investigates the largest moves first, up to a limit).
      <button type="button" class="small" data-action="investigate">Investigate the rest</button>`;
  } else {
    banner.className = "banner";
    banner.innerHTML = "";
  }
  banner.hidden = !banner.innerHTML;

  $("moves-list").innerHTML = moves.length
    ? moves.map(renderMove).join("")
    : `<li class="empty">No ${{ both: "moves", up: "gains", down: "drops" }[state.direction]} stored.</li>`;
}

function renderMove(m) {
  const s = moveState(m);
  const open = state.expanded.has(m.date);
  const e = m.explanation;
  const context = [
    m.market_pct_change !== null ? `S&P 500 ${formatPct(m.market_pct_change)}` : "",
    m.sector_pct_change !== null ? `sector ${formatPct(m.sector_pct_change)}` : "",
  ]
    .filter(Boolean)
    .join(" · ");
  const badge = e
    ? `<span class="driver ${e.primary_driver}" title="Main driver">${e.primary_driver}</span>`
    : "";
  const headline = e
    ? `<span class="summary-line">${escapeHtml(e.summary)}</span>`
    : `<span class="state ${s.key}">${s.key === "running" ? '<span class="spinner"></span>' : ""}${escapeHtml(s.label)}</span>`;

  return `
    <li class="move ${open ? "open" : ""} ${s.key}">
      <button class="move-row" type="button" data-date="${m.date}" aria-expanded="${open}">
        <span class="move-date">${formatDate(m.date, true)}</span>
        <span class="move-pct ${m.direction}">${formatPct(m.pct_change)}</span>
        <span class="move-context">${context}</span>
        <span class="move-badge">${badge}</span>
        <span class="move-headline">${headline}</span>
      </button>
      ${open ? renderMoveDetail(m, s) : ""}
    </li>`;
}

function renderMoveDetail(m, s) {
  const e = m.explanation;
  const parts = [];
  if (e) {
    parts.push(`<p class="move-summary">${escapeHtml(e.summary)}</p>`);
    parts.push(
      e.evidence.length
        ? `<ol class="evidence">${e.evidence.map(renderEvidence).join("")}</ol>`
        : `<p class="hint">No sources survived the citation check.</p>`,
    );
    const usage = e.usage
      ? `Investigation used ${formatTokens(e.usage.input_tokens)} input and ` +
        `${formatTokens(e.usage.output_tokens)} output tokens, ${formatCost(e.usage.cost_usd)}. `
      : "";
    parts.push(`<p class="hint">${usage}Sources consulted: ${escapeHtml(e.sources_consulted.join(", ") || "none")}.</p>`);
  } else if (s.key === "failed") {
    parts.push(`<p class="error">${escapeHtml(m.error || "Unknown error")}</p>`);
  } else if (s.key === "waiting") {
    parts.push(`<p class="hint">This move has not been investigated yet.</p>`);
  } else if (s.key === "today") {
    parts.push(`<p class="hint">Today's move is investigated after the market closes, since the
      price and the news can still change.</p>`);
  }
  if (m.error && e) {
    parts.push(`<p class="hint">The last re-investigation failed: ${escapeHtml(m.error)}</p>`);
  }
  if (!m.investigating && s.key !== "today") {
    const label = e ? "Investigate again" : s.key === "failed" ? "Retry" : "Investigate now";
    parts.push(
      `<button type="button" class="small ghost" data-action="investigate-one" data-date="${m.date}">${label}</button>`,
    );
  }
  return `<div class="move-detail">${parts.join("")}</div>`;
}

function renderEvidence(ev) {
  const src = ev.source;
  const title = escapeHtml(src.title);
  const link = isWebLink(src.uri)
    ? `<a href="${escapeHtml(src.uri)}" target="_blank" rel="noopener noreferrer">${title}</a>`
    : `<span class="evidence-title">${title}</span>`;
  const host = isWebLink(src.uri) ? new URL(src.uri).hostname.replace(/^www\./, "") : src.name;
  const meta = [
    escapeHtml(host),
    src.published_at ? formatDate(src.published_at) : "",
    escapeHtml(src.type.replace("_", " ")),
  ]
    .filter(Boolean)
    .join(" · ");
  return `
    <li class="evidence-item">
      <div class="evidence-head">
        <span class="rank">#${ev.rank}</span>
        ${link}
      </div>
      <div class="evidence-meta">
        <span class="category ${ev.category}">${ev.category}</span>
        <span class="relevance" title="Relevance ${ev.relevance_score.toFixed(2)}">
          <span style="width:${Math.round(ev.relevance_score * 100)}%"></span>
        </span>
        <span>${meta}</span>
      </div>
      <p class="rationale">${escapeHtml(ev.rationale)}</p>
    </li>`;
}

async function investigate(params, force = false) {
  const ticker = state.focusTicker;
  if (!ticker) return;
  const query = new URLSearchParams({ ...params, force: String(force) });
  try {
    await api(`/tickers/${encodeURIComponent(ticker)}/investigate?${query}`, { method: "POST" });
  } catch (error) {
    $("moves-banner").hidden = false;
    $("moves-banner").className = "banner error";
    $("moves-banner").textContent = error.message;
    return;
  }
  await loadMoves();
  loadTickers();
}

function startPolling() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(async () => {
    await loadMoves();
    loadTickers();
  }, POLL_MS);
}

function stopPolling() {
  if (state.pollTimer) loadUsage(); // investigations just finished: spend changed
  clearInterval(state.pollTimer);
  state.pollTimer = null;
}

// --- chat ------------------------------------------------------------------------------

function setFocus(ticker) {
  state.focusTicker = ticker;
  if (ticker) localStorage.setItem(FOCUS_KEY, ticker);
  else localStorage.removeItem(FOCUS_KEY);
  $("focus-chip").hidden = !ticker;
  $("focus-ticker").textContent = ticker || "";
  document.querySelectorAll(".ticker-card").forEach((card) => {
    card.classList.toggle("focused", card.dataset.ticker === ticker);
  });
  updateSuggestions();
}

function addMessage(role, html) {
  const item = document.createElement("li");
  item.className = `message ${role}`;
  item.innerHTML = html;
  $("messages").append(item);
  item.scrollIntoView({ behavior: "smooth", block: "end" });
  return item;
}

function renderCitations(citations) {
  if (!citations.length) return "";
  const cards = citations
    .map((c) => {
      const title = escapeHtml(c.title);
      const link = isWebLink(c.uri)
        ? `<a href="${escapeHtml(c.uri)}" target="_blank" rel="noopener noreferrer">${title}</a>`
        : `<span>${title}</span>`;
      return `
        <li class="citation">
          <span class="cite-meta">${escapeHtml(c.ticker)} · ${formatDate(c.date)} · #${c.rank}
            · ${escapeHtml(c.category)} · ${escapeHtml(c.source_type.replace("_", " "))}</span>
          ${link}
        </li>`;
    })
    .join("");
  return `<div class="citations"><span class="cite-label">Sources</span><ol>${cards}</ol></div>`;
}

async function sendMessage(event) {
  event.preventDefault();
  const input = $("chat-input");
  const message = input.value.trim();
  if (!message || state.sending) return;

  state.sending = true;
  $("send").disabled = true;
  input.value = "";
  addMessage("user", `<p>${escapeHtml(message)}</p>`);
  const pending = addMessage("assistant thinking", "<p>Thinking…</p>");

  try {
    const answer = await api("/chat", {
      method: "POST",
      body: JSON.stringify({
        message,
        session_id: state.sessionId,
        ticker: state.focusTicker,
      }),
    });
    setSession(answer.session_id);
    pending.className = "message assistant";
    pending.innerHTML =
      renderMarkdown(answer.answer) +
      renderCitations(answer.citations) +
      renderUsage(answer.model, answer.usage);
    loadUsage();
  } catch (error) {
    pending.className = "message assistant error";
    pending.innerHTML = `<p>${escapeHtml(error.message)}</p>`;
  } finally {
    state.sending = false;
    $("send").disabled = false;
    input.focus();
  }
}

function setSession(sessionId) {
  state.sessionId = sessionId;
  if (sessionId) localStorage.setItem(SESSION_KEY, sessionId);
  else localStorage.removeItem(SESSION_KEY);
}

function newChat() {
  setSession(null);
  $("messages").innerHTML = "";
  showWelcome();
  closeHistory();
  $("chat-input").focus();
}

// --- saved chats -----------------------------------------------------------------------

async function openChat(sessionId) {
  try {
    const detail = await api(`/chat/sessions/${encodeURIComponent(sessionId)}`);
    setSession(sessionId);
    $("messages").innerHTML = "";
    for (const m of detail.messages) {
      if (m.role === "user") {
        const focus = m.ticker ? `<span class="message-focus">${escapeHtml(m.ticker)}</span>` : "";
        addMessage("user", `${focus}<p>${escapeHtml(m.content)}</p>`);
      } else {
        addMessage(
          "assistant",
          renderMarkdown(m.content) + renderCitations(m.citations) + renderUsage(m.model, m.usage),
        );
      }
    }
    if (!detail.messages.length) showWelcome();
    // Show the moves of the ticker the conversation was last about.
    const lastTicker = [...detail.messages].reverse().find((m) => m.ticker)?.ticker;
    if (lastTicker && lastTicker !== state.focusTicker) selectTicker(lastTicker);
  } catch {
    // The chat was deleted (or the database reset): start fresh.
    setSession(null);
    $("messages").innerHTML = "";
    showWelcome();
  }
  closeHistory();
}

async function loadHistory() {
  const list = $("history-list");
  try {
    const { sessions } = await api("/chat/sessions");
    list.innerHTML = sessions.length
      ? sessions
          .map(
            (s) => `
        <li class="history-item ${s.id === state.sessionId ? "current" : ""}">
          <button type="button" class="history-open" data-session="${escapeHtml(s.id)}">
            <span class="history-title">${escapeHtml(s.title)}</span>
            <span class="history-meta">${formatTimestamp(s.updated_at)} · ${s.messages / 2} ${
              s.messages === 2 ? "question" : "questions"
            }</span>
          </button>
          <button type="button" class="history-delete" data-session="${escapeHtml(s.id)}"
                  aria-label="Delete this chat" title="Delete this chat">×</button>
        </li>`,
          )
          .join("")
      : `<li class="empty">No saved chats yet.</li>`;
  } catch (error) {
    list.innerHTML = `<li class="error">${escapeHtml(error.message)}</li>`;
  }
}

function toggleHistory() {
  const panel = $("history");
  if (panel.hidden) {
    panel.hidden = false;
    $("history-toggle").setAttribute("aria-expanded", "true");
    loadHistory();
  } else {
    closeHistory();
  }
}

function closeHistory() {
  $("history").hidden = true;
  $("history-toggle").setAttribute("aria-expanded", "false");
}

async function deleteChat(sessionId) {
  try {
    await api(`/chat/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  } catch (error) {
    // Already gone: refreshing the list below shows the current state.
  }
  if (sessionId === state.sessionId) {
    setSession(null);
    $("messages").innerHTML = "";
    showWelcome();
  }
  loadHistory();
}

// An example question about the focused ticker: its largest stored move, or a generic one.
function exampleQuestion() {
  const report = state.report;
  if (report && report.ticker === state.focusTicker && report.movements.length) {
    const biggest = report.movements.reduce((a, b) =>
      Math.abs(b.pct_change) > Math.abs(a.pct_change) ? b : a,
    );
    const day = new Date(`${biggest.date}T12:00:00`).toLocaleDateString(undefined, {
      month: "short",
      day: "numeric",
    });
    const verb = biggest.direction === "up" ? "jump" : "drop";
    return `Why did ${report.ticker} ${verb} on ${day}?`;
  }
  if (state.focusTicker) return `Why has ${state.focusTicker} moved recently?`;
  return "What were the biggest moves recently?";
}

function updateSuggestions() {
  const example = exampleQuestion();
  $("chat-input").placeholder = example;
  const intro = document.querySelector(".message.intro em");
  if (intro) intro.textContent = `“${example}”`;
}

function showWelcome() {
  addMessage(
    "assistant intro",
    `<p>Ask things like <em>“${escapeHtml(exampleQuestion())}”</em> or ` +
      "<em>“Which moves were driven by macro news?”</em>. Answers use only what is already " +
      "stored, so fetch a ticker first to add it.</p>",
  );
}

// --- usage and spend -------------------------------------------------------------------

function formatCount(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  return formatTokens(n);
}

function usageTable(title, rows, keyLabel, formatKey = (k) => escapeHtml(k)) {
  if (!rows.length) return "";
  const maxCost = Math.max(...rows.map((r) => r.cost_usd), 0.000001);
  const body = rows
    .map(
      (r) => `
      <tr>
        <td class="usage-key">${formatKey(r.key)}</td>
        <td class="num">${r.calls}</td>
        <td class="num">${formatCount(r.input_tokens)}</td>
        <td class="num">${formatCount(r.cached_input_tokens)}</td>
        <td class="num">${formatCount(r.output_tokens)}</td>
        <td class="num cost-cell">
          <span class="cost-bar" style="width:${Math.round((r.cost_usd / maxCost) * 100)}%"></span>
          <span>${formatCost(r.cost_usd)}</span>
        </td>
      </tr>`,
    )
    .join("");
  return `
    <section class="usage-section">
      <h3>${title}</h3>
      <table class="usage-table">
        <thead><tr>
          <th>${keyLabel}</th><th class="num">Calls</th><th class="num">Input</th>
          <th class="num">Cached</th><th class="num">Output</th><th class="num">Cost</th>
        </tr></thead>
        <tbody>${body}</tbody>
      </table>
    </section>`;
}

function renderUsageReport(report) {
  const t = report.totals;
  const parts = [];

  const a = report.account;
  if (a) {
    const usedPct = a.total_credits_usd ? Math.min((a.total_usage_usd / a.total_credits_usd) * 100, 100) : 0;
    parts.push(`
      <section class="account">
        <div class="account-line">
          <strong>${formatCost(a.remaining_usd)}</strong> left on your OpenRouter account
          <span class="hint">· ${formatCost(a.total_usage_usd)} spent of ${formatCost(a.total_credits_usd)} bought</span>
        </div>
        <div class="account-bar"><span style="width:${usedPct.toFixed(1)}%"></span></div>
        <p class="hint">Account-wide, as OpenRouter reports it (includes anything else using this key).</p>
      </section>`);
  } else if (report.account_error) {
    parts.push(`<p class="error">Could not read the account balance: ${escapeHtml(report.account_error)}</p>`);
  }

  const cachedPct = t.input_tokens ? Math.round((t.cached_input_tokens / t.input_tokens) * 100) : 0;
  parts.push(`
    <section class="usage-tiles">
      <div class="tile"><span class="tile-label">Spent by this app</span><strong>${formatCost(t.cost_usd)}</strong></div>
      <div class="tile"><span class="tile-label">Model calls</span><strong>${t.calls}</strong></div>
      <div class="tile"><span class="tile-label">Input tokens</span><strong>${formatCount(t.input_tokens)}</strong>
        <span class="hint">${cachedPct}% from cache</span></div>
      <div class="tile"><span class="tile-label">Output tokens</span><strong>${formatCount(t.output_tokens)}</strong></div>
    </section>`);

  if (!t.calls) {
    parts.push(`<p class="hint">No model calls recorded yet. Fetch a ticker or ask a question.</p>`);
  } else {
    const kindLabel = (k) => (k === "investigation" ? "Investigating moves" : k === "chat" ? "Chat" : escapeHtml(k));
    parts.push(usageTable("By model", report.by_model, "Model"));
    parts.push(usageTable("By activity", report.by_kind, "Activity", kindLabel));
    parts.push(usageTable("By ticker", report.by_ticker, "Ticker"));
    parts.push(usageTable("By day (UTC)", report.by_day, "Day", (k) => formatDate(k)));
    parts.push(
      `<p class="hint">Recorded since ${formatTimestamp(report.recorded_since)}. Every call made
      while investigating moves or answering chat is counted, including failed attempts.</p>`,
    );
  }
  return parts.join("");
}

async function loadUsage() {
  const body = $("usage-body");
  try {
    const report = await api("/usage");
    body.innerHTML = renderUsageReport(report);
    $("usage-badge").textContent = report.totals.calls ? ` · ${formatCost(report.totals.cost_usd)}` : "";
  } catch (error) {
    body.innerHTML = `<p class="error">${escapeHtml(error.message)}</p>`;
  }
}

// --- resizable chat column -------------------------------------------------------------

const CHAT_WIDTH_KEY = "stock-move-explainer.chat-width";
const CHAT_MIN = 300;
const MOVES_MIN = 360; // keep the moves panel usable
const DEFAULT_CHAT_WIDTH = 480;

function setChatWidth(px, save = true) {
  const layout = document.querySelector(".layout");
  const sidebar = document.querySelector(".sidebar").getBoundingClientRect().width;
  const max = Math.max(CHAT_MIN, layout.getBoundingClientRect().width - sidebar - MOVES_MIN - 7);
  const width = Math.round(Math.min(Math.max(px, CHAT_MIN), max));
  layout.style.setProperty("--chat-width", `${width}px`);
  const resizer = $("chat-resizer");
  resizer.setAttribute("aria-valuenow", String(width));
  resizer.setAttribute("aria-valuemin", String(CHAT_MIN));
  resizer.setAttribute("aria-valuemax", String(Math.round(max)));
  if (save) localStorage.setItem(CHAT_WIDTH_KEY, String(width));
  return width;
}

function currentChatWidth() {
  return document.querySelector(".chat").getBoundingClientRect().width;
}

function initChatResizer() {
  const resizer = $("chat-resizer");
  const saved = Number(localStorage.getItem(CHAT_WIDTH_KEY));
  setChatWidth(saved || DEFAULT_CHAT_WIDTH, false);

  resizer.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    resizer.setPointerCapture(event.pointerId);
    resizer.classList.add("dragging");
    document.body.classList.add("resizing");
  });
  resizer.addEventListener("pointermove", (event) => {
    if (!resizer.hasPointerCapture(event.pointerId)) return;
    const right = document.querySelector(".layout").getBoundingClientRect().right;
    setChatWidth(right - event.clientX);
  });
  const stop = (event) => {
    if (resizer.hasPointerCapture(event.pointerId)) resizer.releasePointerCapture(event.pointerId);
    resizer.classList.remove("dragging");
    document.body.classList.remove("resizing");
  };
  resizer.addEventListener("pointerup", stop);
  resizer.addEventListener("pointercancel", stop);
  resizer.addEventListener("dblclick", () => setChatWidth(DEFAULT_CHAT_WIDTH));
  resizer.addEventListener("keydown", (event) => {
    const step = event.shiftKey ? 80 : 24;
    if (event.key === "ArrowLeft") setChatWidth(currentChatWidth() + step); // chat grows leftwards
    else if (event.key === "ArrowRight") setChatWidth(currentChatWidth() - step);
    else return;
    event.preventDefault();
  });
  // Keep the width within bounds when the window shrinks.
  window.addEventListener("resize", () => setChatWidth(currentChatWidth(), false));
}

// --- wiring ----------------------------------------------------------------------------

initChatResizer();

$("usage-open").addEventListener("click", () => {
  $("usage-dialog").showModal();
  loadUsage();
});
$("usage-close").addEventListener("click", () => $("usage-dialog").close());
$("usage-refresh").addEventListener("click", loadUsage);
$("usage-dialog").addEventListener("click", (event) => {
  if (event.target === $("usage-dialog")) $("usage-dialog").close(); // click outside closes
});

$("add-ticker").addEventListener("submit", fetchTicker);
$("reload-tickers").addEventListener("click", loadTickers);
$("chat-form").addEventListener("submit", sendMessage);
$("new-chat").addEventListener("click", newChat);
$("clear-focus").addEventListener("click", () => selectTicker(null));
$("ticker-list").addEventListener("click", (event) => {
  const card = event.target.closest(".ticker-card");
  if (card) selectTicker(card.dataset.ticker);
});
$("moves-list").addEventListener("click", (event) => {
  const action = event.target.closest("[data-action='investigate-one']");
  if (action) {
    const day = action.dataset.date;
    investigate({ start: day, end: day }, true);
    return;
  }
  const row = event.target.closest(".move-row");
  if (!row) return;
  const day = row.dataset.date;
  if (state.expanded.has(day)) state.expanded.delete(day);
  else state.expanded.add(day);
  renderMoves();
});
$("moves-banner").addEventListener("click", (event) => {
  if (!event.target.closest("[data-action='investigate']") || !state.report) return;
  investigate({ start: state.report.window.start, end: state.report.window.end });
});
document.querySelector(".segmented").addEventListener("click", (event) => {
  const button = event.target.closest(".seg");
  if (!button) return;
  state.direction = button.dataset.direction;
  document.querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b === button));
  if (state.report) renderMoves();
});
$("moves-sort").addEventListener("change", (event) => {
  state.sort = event.target.value;
  if (state.report) renderMoves();
});
$("chat-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("chat-form").requestSubmit();
  }
});

$("history-toggle").addEventListener("click", toggleHistory);
$("history-list").addEventListener("click", (event) => {
  const remove = event.target.closest(".history-delete");
  if (remove) {
    deleteChat(remove.dataset.session);
    return;
  }
  const open = event.target.closest(".history-open");
  if (open) openChat(open.dataset.session);
});

loadUsage();
const savedTicker = localStorage.getItem(FOCUS_KEY);
loadTickers().then(() => {
  if (savedTicker) selectTicker(savedTicker);
});
if (state.sessionId) openChat(state.sessionId);
else showWelcome();
