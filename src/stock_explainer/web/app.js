// Stock Move Explainer UI: a list of stored tickers and a chat over the stored findings.
// No framework and no build step; it talks to the same JSON API as any other client.

const $ = (id) => document.getElementById(id);

// The chat session lives in memory only: a reload starts a new conversation, so the
// model never remembers messages the page no longer shows.
const state = {
  sessionId: null,
  focusTicker: null,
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

function formatDate(iso) {
  if (!iso) return "–";
  return new Date(`${iso.slice(0, 10)}T12:00:00`).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function formatCost(usd) {
  if (usd === null || usd === undefined) return "cost unknown";
  return usd > 0 && usd < 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(2)}`;
}

function formatTokens(n) {
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
}

function renderUsage(model, usage) {
  if (!usage) return "";
  const cached = usage.cached_input_tokens
    ? ` (${formatTokens(usage.cached_input_tokens)} cached)`
    : "";
  return `<div class="usage">${escapeHtml(model)} · ${formatTokens(usage.input_tokens)} in${cached}
    · ${formatTokens(usage.output_tokens)} out · ${formatCost(usage.cost_usd)}</div>`;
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
  const focused = t.ticker === state.focusTicker ? " focused" : "";
  const chips = [
    `<span class="count">${c.movements} moves</span>`,
    c.explained ? `<span class="count ok">${c.explained} explained</span>` : "",
    c.pending ? `<span class="count pending">${c.pending} pending</span>` : "",
    c.failed ? `<span class="count failed">${c.failed} failed</span>` : "",
  ].join("");
  return `
    <li>
      <button class="ticker-card${focused}" type="button" data-ticker="${escapeHtml(t.ticker)}"
              title="Focus the chat on ${escapeHtml(t.ticker)}">
        <div class="ticker-top">
          <span class="symbol">${escapeHtml(t.ticker)}</span>
          <span class="name">${escapeHtml(t.company_name)}</span>
        </div>
        <div class="range">Prices ${formatDate(t.cached_from)} – ${formatDate(t.cached_to)}</div>
        <div class="counts">${chips}</div>
        <div class="updated">Last explained ${formatTimestamp(t.last_explained_at)}
          · ${formatCost(t.total_cost_usd)} spent</div>
      </button>
    </li>`;
}

async function fetchTicker(event) {
  event.preventDefault();
  const ticker = $("ticker-input").value.trim().toUpperCase();
  const lookback = $("lookback-input").value;
  if (!ticker) return;

  const form = $("add-ticker");
  const status = $("add-status");
  form.classList.add("busy");
  form.querySelectorAll("input, select, button").forEach((el) => (el.disabled = true));
  status.className = "status";
  status.textContent = `Fetching ${ticker} and explaining its moves. The first time can take a few minutes…`;

  try {
    const report = await api(
      `/tickers/${encodeURIComponent(ticker)}?lookback_days=${lookback}&include_prices=false`,
    );
    const c = report.counts;
    status.textContent =
      `${report.ticker}: ${c.movements} moves of ${report.threshold_pct}% or more ` +
      `(${c.explained} explained, ${c.pending} pending, ${c.failed} failed), ` +
      `${formatCost(report.total_cost_usd)} spent on them so far.` +
      (c.pending ? " Fetch again to explain the pending ones." : "");
    $("ticker-input").value = "";
    setFocus(report.ticker);
  } catch (error) {
    status.className = "status error";
    status.textContent = error.message;
  } finally {
    form.classList.remove("busy");
    form.querySelectorAll("input, select, button").forEach((el) => (el.disabled = false));
    await loadTickers();
  }
}

// --- chat ------------------------------------------------------------------------------

function setFocus(ticker) {
  state.focusTicker = ticker;
  $("focus-chip").hidden = !ticker;
  $("focus-ticker").textContent = ticker || "";
  document.querySelectorAll(".ticker-card").forEach((card) => {
    card.classList.toggle("focused", card.dataset.ticker === ticker);
  });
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
    state.sessionId = answer.session_id;
    pending.className = "message assistant";
    pending.innerHTML =
      renderMarkdown(answer.answer) +
      renderCitations(answer.citations) +
      renderUsage(answer.model, answer.usage);
    loadTickers(); // the chat may have analysed a new ticker
  } catch (error) {
    pending.className = "message assistant error";
    pending.innerHTML = `<p>${escapeHtml(error.message)}</p>`;
  } finally {
    state.sending = false;
    $("send").disabled = false;
    input.focus();
  }
}

function newChat() {
  state.sessionId = null;
  $("messages").innerHTML = "";
  showWelcome();
  $("chat-input").focus();
}

function showWelcome() {
  addMessage(
    "assistant intro",
    "<p>Fetch a ticker on the left, then ask things like <em>“Why did NVDA drop on Nov 20?”</em> " +
      "or <em>“Which moves were driven by macro news?”</em>. Answers use only what is already " +
      "stored, so fetch a ticker first to add it.</p>",
  );
}

// --- wiring ----------------------------------------------------------------------------

$("add-ticker").addEventListener("submit", fetchTicker);
$("reload-tickers").addEventListener("click", loadTickers);
$("chat-form").addEventListener("submit", sendMessage);
$("new-chat").addEventListener("click", newChat);
$("clear-focus").addEventListener("click", () => setFocus(null));
$("ticker-list").addEventListener("click", (event) => {
  const card = event.target.closest(".ticker-card");
  if (card) setFocus(card.dataset.ticker === state.focusTicker ? null : card.dataset.ticker);
});
$("chat-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("chat-form").requestSubmit();
  }
});

showWelcome();
loadTickers();
