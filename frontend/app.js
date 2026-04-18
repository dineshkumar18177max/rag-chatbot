/* ════════════════════════════════════════════
   app.js – RAG Chatbot Frontend Logic
   ════════════════════════════════════════════ */

const API_BASE = "http://localhost:8000";  // change to your deployed URL

/* ── DOM refs ────────────────────────────── */
const sidebar       = document.getElementById("sidebar");
const sidebarToggle = document.getElementById("sidebarToggle");
const sidebarOpen   = document.getElementById("sidebarOpen");
const dropZone      = document.getElementById("dropZone");
const fileInput     = document.getElementById("fileInput");
const fileList      = document.getElementById("fileList");
const uploadBtn     = document.getElementById("uploadBtn");
const messages      = document.getElementById("messages");
const welcome       = document.getElementById("welcome");
const queryInput    = document.getElementById("queryInput");
const sendBtn       = document.getElementById("sendBtn");
const charCount     = document.getElementById("charCount");
const toast         = document.getElementById("toast");
const streamToggle  = document.getElementById("streamToggle");
const sourcesToggle = document.getElementById("sourcesToggle");
const clearSession  = document.getElementById("clearSession");
const sessionDisplay= document.getElementById("sessionIdDisplay");
const statusBadge   = document.getElementById("statusBadge");

const metricLatency = document.getElementById("metricLatency");
const metricScore   = document.getElementById("metricScore");
const metricSources = document.getElementById("metricSources");
const metricTurns   = document.getElementById("metricTurns");

/* ── State ───────────────────────────────── */
let sessionId    = null;
let turnCount    = 0;
let selectedFiles= [];
let isQuerying   = false;

/* ── Sidebar toggle ──────────────────────── */
sidebarToggle.addEventListener("click", () => toggleSidebar(true));
sidebarOpen.addEventListener("click",   () => toggleSidebar(false));

function toggleSidebar(collapse) {
  sidebar.classList.toggle("collapsed", collapse);
  sidebarOpen.classList.toggle("hidden", !collapse);
}

/* ── File drag-and-drop ──────────────────── */
dropZone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", e => addFiles([...e.target.files]));

dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  addFiles([...e.dataTransfer.files]);
});

function addFiles(files) {
  const allowed = files.filter(f => /\.(pdf|txt|md)$/i.test(f.name));
  if (allowed.length < files.length) showToast("Only .pdf, .txt, .md files are supported.", "error");
  selectedFiles = [...new Map([...selectedFiles, ...allowed].map(f => [f.name, f])).values()];
  renderFileList();
  uploadBtn.disabled = selectedFiles.length === 0;
}

function renderFileList() {
  fileList.innerHTML = selectedFiles.map(f => `
    <div class="file-item">
      <span class="file-dot"></span>
      <span class="file-name" title="${f.name}">${f.name}</span>
      <span style="color:var(--text-muted);font-size:.7rem">${(f.size/1024).toFixed(0)} KB</span>
    </div>
  `).join("");
}

/* ── Upload ──────────────────────────────── */
uploadBtn.addEventListener("click", async () => {
  if (!selectedFiles.length) return;
  uploadBtn.disabled = true;
  uploadBtn.textContent = "Ingesting…";

  const fd = new FormData();
  selectedFiles.forEach(f => fd.append("files", f));

  try {
    const res = await fetch(`${API_BASE}/upload-documents`, { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    showToast(`✓ ${data.processed.length} file(s) ingested (${data.total_chunks} chunks)`, "success");
    selectedFiles = [];
    renderFileList();
    fileInput.value = "";
  } catch (err) {
    showToast(`Upload error: ${err.message}`, "error");
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.innerHTML = `<svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
      <polyline points="16,16 12,12 8,16"/><line x1="12" y1="12" x2="12" y2="21"/>
      <path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/></svg> Ingest Documents`;
  }
});

/* ── Query input ─────────────────────────── */
queryInput.addEventListener("input", () => {
  const len = queryInput.value.length;
  charCount.textContent = `${len} / 2000`;
  sendBtn.disabled = len === 0 || isQuerying;
  autoResize(queryInput);
});

queryInput.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!sendBtn.disabled) sendMessage(); }
});

document.querySelectorAll(".sample-chip").forEach(chip => {
  chip.addEventListener("click", () => {
    queryInput.value = chip.dataset.query;
    queryInput.dispatchEvent(new Event("input"));
    queryInput.focus();
  });
});

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 140) + "px";
}

/* ── Send message ────────────────────────── */
sendBtn.addEventListener("click", sendMessage);

async function sendMessage() {
  const query = queryInput.value.trim();
  if (!query || isQuerying) return;

  isQuerying = true;
  sendBtn.disabled = true;
  queryInput.value = "";
  charCount.textContent = "0 / 2000";
  autoResize(queryInput);

  hideWelcome();
  appendUserMessage(query);
  const typingRow = appendTypingIndicator();
  setStatus("Thinking…");

  const streaming = streamToggle.checked;

  try {
    if (streaming) {
      await handleStream(query, typingRow);
    } else {
      await handleQuery(query, typingRow);
    }
  } catch (err) {
    typingRow.remove();
    appendBotMessage(`⚠️ Error: ${err.message}`, [], {}, {});
    showToast(err.message, "error");
  } finally {
    isQuerying = false;
    sendBtn.disabled = queryInput.value.trim().length === 0;
    setStatus("Ready");
  }
}

/* ── Non-streaming query ─────────────────── */
async function handleQuery(query, typingRow) {
  const body = {
    query,
    session_id: sessionId,
    top_k: 5,
    stream: false,
    include_sources: true,
  };

  const res = await fetch(`${API_BASE}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Query failed");

  sessionId = data.session_id;
  turnCount++;
  typingRow.remove();

  appendBotMessage(data.answer, data.sources, data.retrieval_metrics, data.response_metrics, data.latency_ms);
  updateMetrics(data);
  updateSessionDisplay();
}

/* ── Streaming query ─────────────────────── */
async function handleStream(query, typingRow) {
  const body = {
    query,
    session_id: sessionId,
    top_k: 5,
    stream: true,
    include_sources: true,
  };

  const res = await fetch(`${API_BASE}/query/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Stream failed");
  }

  typingRow.remove();
  const { bubble, row } = createBotBubble();
  messages.appendChild(row);
  scrollToBottom();

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let sources = [];

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split("\n\n");
    buffer = lines.pop();

    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const raw = line.slice(6);
      if (raw === "[DONE]") break;

      try {
        const payload = JSON.parse(raw);
        if (payload.session_id) { sessionId = payload.session_id; sources = payload.sources || []; updateSessionDisplay(); }
        if (payload.token) { bubble.innerHTML += escapeHtml(payload.token); scrollToBottom(); }
      } catch (_) {}
    }
  }

  turnCount++;
  if (sourcesToggle.checked && sources.length) {
    appendSources(row, sources);
  }
  metricSources.textContent = sources.length;
  metricTurns.textContent = turnCount;
}

/* ── DOM helpers ─────────────────────────── */
function hideWelcome() {
  if (welcome && welcome.parentNode) welcome.remove();
}

function appendUserMessage(text) {
  const row = document.createElement("div");
  row.className = "message-row user";
  row.innerHTML = `<div class="message-bubble">${escapeHtml(text)}</div>`;
  messages.appendChild(row);
  scrollToBottom();
}

function createBotBubble() {
  const row = document.createElement("div");
  row.className = "message-row bot";
  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  row.appendChild(bubble);
  return { bubble, row };
}

function appendBotMessage(text, sources, retMetrics, respMetrics, latency) {
  const { bubble, row } = createBotBubble();
  bubble.innerHTML = renderMarkdown(text);
  messages.appendChild(row);

  if (sourcesToggle.checked && sources.length) appendSources(row, sources);

  if (latency) {
    const mrow = document.createElement("div");
    mrow.className = "metrics-row";
    mrow.innerHTML = `
      <span>⏱ ${latency} ms</span>
      <span>📊 score ${(retMetrics.avg_similarity_score ?? 0).toFixed(3)}</span>
      <span>📄 ${sources.length} source(s)</span>
    `;
    row.appendChild(mrow);
  }

  scrollToBottom();
}

function appendSources(row, sources) {
  const srow = document.createElement("div");
  srow.className = "sources-row";
  srow.innerHTML = sources.map(s => `<span class="source-chip">📌 ${s}</span>`).join("");
  row.appendChild(srow);
}

function appendTypingIndicator() {
  const row = document.createElement("div");
  row.className = "message-row bot";
  row.innerHTML = `<div class="typing-indicator"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>`;
  messages.appendChild(row);
  scrollToBottom();
  return row;
}

/* ── Metrics ─────────────────────────────── */
function updateMetrics(data) {
  metricLatency.textContent = data.latency_ms || "—";
  metricScore.textContent = data.retrieval_metrics?.avg_similarity_score?.toFixed(3) ?? "—";
  metricSources.textContent = data.sources?.length ?? "—";
  metricTurns.textContent = turnCount;
}

function updateSessionDisplay() {
  sessionDisplay.textContent = sessionId ? sessionId.slice(0, 28) + "…" : "Not started";
}

function setStatus(text) {
  const dot = statusBadge.querySelector(".status-dot");
  statusBadge.lastChild.textContent = text;
  dot.style.background = text === "Ready" ? "var(--success)" : "var(--warning)";
}

/* ── Session clear ───────────────────────── */
clearSession.addEventListener("click", async () => {
  if (sessionId) {
    try { await fetch(`${API_BASE}/sessions/${sessionId}`, { method: "DELETE" }); } catch (_) {}
  }
  sessionId = null;
  turnCount = 0;
  messages.innerHTML = '';
  // Re-add welcome
  const w = document.createElement("div");
  w.className = "welcome";
  w.id = "welcome";
  w.innerHTML = `
    <div class="welcome-icon"><svg width="64" height="64" viewBox="0 0 64 64" fill="none">
      <circle cx="32" cy="32" r="30" stroke="url(#wg2)" stroke-width="1.5"/>
      <path d="M20 32 Q32 20 44 32 Q32 44 20 32 Z" stroke="url(#wg2)" stroke-width="1.5" fill="none"/>
      <circle cx="32" cy="32" r="5" fill="url(#wg2)"/>
      <defs><linearGradient id="wg2" x1="2" y1="2" x2="62" y2="62" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#6366f1"/><stop offset="100%" stop-color="#a78bfa"/>
      </linearGradient></defs></svg></div>
    <h2 class="welcome-title">New Session</h2>
    <p class="welcome-sub">Chat history cleared. Upload documents and ask a new question.</p>`;
  messages.appendChild(w);
  updateSessionDisplay();
  [metricLatency, metricScore, metricSources, metricTurns].forEach(el => el.textContent = "—");
  showToast("Session cleared", "success");
});

/* ── Utilities ───────────────────────────── */
function scrollToBottom() {
  messages.scrollTo({ top: messages.scrollHeight, behavior: "smooth" });
}

function showToast(msg, type = "") {
  toast.textContent = msg;
  toast.className = "toast" + (type ? ` ${type}` : "") + " show";
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => { toast.classList.remove("show"); }, 3200);
}

function escapeHtml(str) {
  return str.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")
            .replace(/"/g,"&quot;").replace(/'/g,"&#039;");
}

function renderMarkdown(text) {
  // Simple markdown → HTML (no external lib needed for basic formatting)
  return text
    .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")
    .replace(/```([\s\S]*?)```/g, "<pre><code>$1</code></pre>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    .replace(/^#{1,3} (.+)$/gm, "<strong>$1</strong>")
    .replace(/^- (.+)$/gm, "<li>$1</li>")
    .replace(/(<li>[\s\S]+<\/li>)/g, "<ul>$1</ul>")
    .replace(/\n\n/g, "</p><p>")
    .replace(/\n/g, "<br>")
    .replace(/^/, "<p>").replace(/$/, "</p>")
    .replace(/<p><\/p>/g, "");
}

/* ── Health check on load ────────────────── */
(async () => {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (res.ok) showToast("✓ API connected", "success");
    else showToast("⚠ API returned an error", "error");
  } catch {
    showToast("⚠ Cannot reach API at " + API_BASE, "error");
  }
})();
