"use strict";

const STORAGE_KEY = "finrag.chat-history.v1";
const THEME_KEY = "finrag.theme";
const SIDEBAR_KEY = "finrag.sidebar-collapsed";
const MAX_SAVED_CHATS = 12;
const MAX_SAVED_MESSAGES = 40;
const AUTO_COLLAPSE_BREAKPOINT = 1180;
const MOBILE_SIDEBAR_BREAKPOINT = 920;

const STAGE_SEQUENCE = [
  { key: "request_validated", label: "Validate scope & request controls" },
  { key: "finrag_pipeline", label: "Retrieve evidence, validate facts & math" },
  { key: "response_ready", label: "Audit citations & prepare memo" },
];

const emptyScope = () => ({
  tickers: [],
  years: [],
  doc_type: null,
  requested_groups: [],
  required_doc_types: [],
});

function cleanMetrics(candidate) {
  if (!candidate || typeof candidate !== "object") return null;
  const number = (value) => {
    const parsed = Number(value);
    return Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
  };
  const integer = (value) => Math.floor(number(value));
  const inputTokens = integer(candidate.input_tokens);
  const outputTokens = integer(candidate.output_tokens);
  const optionalNumber = (value) => (value === null || value === undefined
    ? null
    : Number.isFinite(Number(value)) && Number(value) >= 0 ? Number(value) : null);
  return {
    latency_ms: number(candidate.latency_ms),
    llm_calls: integer(candidate.llm_calls),
    input_tokens: inputTokens,
    cached_input_tokens: Math.min(inputTokens, integer(candidate.cached_input_tokens)),
    output_tokens: outputTokens,
    total_tokens: Math.max(inputTokens + outputTokens, integer(candidate.total_tokens)),
    estimated_cost_usd: optionalNumber(candidate.estimated_cost_usd),
    embedding_cost_usd: optionalNumber(candidate.embedding_cost_usd),
    total_token_cost_usd: optionalNumber(candidate.total_token_cost_usd),
    client_latency_ms: optionalNumber(candidate.client_latency_ms),
    embedding_input_tokens: integer(candidate.embedding_input_tokens),
    models: Array.isArray(candidate.models)
      ? candidate.models.map((model) => String(model).slice(0, 120)).slice(0, 8)
      : [],
  };
}

function cleanPendingClarification(candidate) {
  if (!candidate || typeof candidate !== "object" || !candidate.scope) return null;
  const originalQuestion = String(candidate.original_question || "").trim().slice(0, 4000);
  if (!originalQuestion) return null;
  return {
    original_question: originalQuestion,
    scope: {
      tickers: Array.isArray(candidate.scope.tickers) ? candidate.scope.tickers.slice(0, 12) : [],
      years: Array.isArray(candidate.scope.years) ? candidate.scope.years.slice(0, 12) : [],
      doc_type: candidate.scope.doc_type || null,
      requested_groups: Array.isArray(candidate.scope.requested_groups)
        ? candidate.scope.requested_groups.slice(0, 24)
        : [],
      required_doc_types: Array.isArray(candidate.scope.required_doc_types)
        ? candidate.scope.required_doc_types.slice(0, 2)
        : [],
    },
    candidate_tickers: Array.isArray(candidate.candidate_tickers)
      ? candidate.candidate_tickers.slice(0, 3)
      : [],
    missing_fields: Array.isArray(candidate.missing_fields)
      ? candidate.missing_fields.slice(0, 4)
      : [],
    query_expansions: Array.isArray(candidate.query_expansions)
      ? candidate.query_expansions.slice(0, 3)
      : [],
  };
}

function safeStorageGet(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeStorageSet(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Storage may be unavailable in strict privacy contexts.
  }
}

const state = {
  catalogue: null,
  chats: [],
  activeChatId: null,
  controller: null,
  busy: false,
  lastAttempt: null,
  theme: safeStorageGet(THEME_KEY) || "system",
  sidebarCollapsed: safeStorageGet(SIDEBAR_KEY) === "true",
  railAutoCollapsed: false,
  drawerOpen: false,
  drawerSources: [],
  activeSourceId: null,
  drawerWidth: 370,
  lastFocusBeforeDrawer: null,
  stageKey: "request_validated",
  stageStartedAt: 0,
  stageTimerId: null,
  paletteIndex: 0,
  paletteCommands: [],
};

const elements = {
  appShell: document.getElementById("appShell"),
  sidebar: document.getElementById("sidebar"),
  brandButton: document.getElementById("brandButton"),
  collapseSidebar: document.getElementById("collapseSidebar"),
  expandSidebarButton: document.getElementById("expandSidebarButton"),
  mobileMenuButton: document.getElementById("mobileMenuButton"),
  sidebarScrim: document.getElementById("sidebarScrim"),
  newChatButton: document.getElementById("newChatButton"),
  railSearchButton: document.getElementById("railSearchButton"),
  railHistoryButton: document.getElementById("railHistoryButton"),
  railSourcesButton: document.getElementById("railSourcesButton"),
  clearHistoryButton: document.getElementById("clearHistoryButton"),
  historySearch: document.getElementById("historySearch"),
  historyCount: document.getElementById("historyCount"),
  historyList: document.getElementById("historyList"),
  indexRow: document.getElementById("indexRow"),
  indexFilter: document.getElementById("indexFilter"),
  traceControl: document.getElementById("traceControl"),
  traceToggle: document.getElementById("traceToggle"),
  sidebarFooter: document.getElementById("sidebarFooter"),
  healthDot: document.getElementById("healthDot"),
  healthDotCompact: document.getElementById("healthDotCompact"),
  indexFooterLabel: document.getElementById("indexFooterLabel"),
  healthText: document.getElementById("healthText"),
  crumbSection: document.getElementById("crumbSection"),
  crumbSep: document.getElementById("crumbSep"),
  conversationTitle: document.getElementById("conversationTitle"),
  themePicker: document.getElementById("themePicker"),
  themeButton: document.getElementById("themeButton"),
  themeIconSystem: document.getElementById("themeIconSystem"),
  themeIconLight: document.getElementById("themeIconLight"),
  themeIconDark: document.getElementById("themeIconDark"),
  themeMenu: document.getElementById("themeMenu"),
  themeChoices: [...document.querySelectorAll("[data-theme-choice]")],
  traceTopButton: document.getElementById("traceTopButton"),
  evidenceToggleButton: document.getElementById("evidenceToggleButton"),
  evidenceCount: document.getElementById("evidenceCount"),
  chatScroll: document.getElementById("chatScroll"),
  welcomePanel: document.getElementById("welcomePanel"),
  corpusDot: document.getElementById("corpusDot"),
  corpusSummary: document.getElementById("corpusSummary"),
  toggleMatrixButton: document.getElementById("toggleMatrixButton"),
  coverageMatrixWrap: document.getElementById("coverageMatrixWrap"),
  coverageTableHead: document.getElementById("coverageTableHead"),
  coverageTableBody: document.getElementById("coverageTableBody"),
  emptyComposerSlot: document.getElementById("emptyComposerSlot"),
  promptGrid: document.getElementById("promptGrid"),
  messages: document.getElementById("messages"),
  stageBar: document.getElementById("stageBar"),
  stageTimer: document.getElementById("stageTimer"),
  stageText: document.getElementById("stageText"),
  stepperList: document.getElementById("stepperList"),
  stopButton: document.getElementById("stopButton"),
  retryBar: document.getElementById("retryBar"),
  retryButton: document.getElementById("retryButton"),
  bottomComposerSlot: document.getElementById("bottomComposerSlot"),
  bottomComposerContainer: document.getElementById("bottomComposerContainer"),
  composerForm: document.getElementById("composerForm"),
  questionInput: document.getElementById("questionInput"),
  companyFilter: document.getElementById("companyFilter"),
  companyPicker: document.getElementById("companyPicker"),
  companyPickerButton: document.getElementById("companyPickerButton"),
  companySelectedText: document.getElementById("companySelectedText"),
  companyMenu: document.getElementById("companyMenu"),
  yearFilter: document.getElementById("yearFilter"),
  docSegTrack: document.getElementById("docSegTrack"),
  docSegThumb: document.getElementById("docSegThumb"),
  docSegButtons: [...document.querySelectorAll("[data-doc-seg]")],
  documentFilter: document.getElementById("documentFilter"),
  sendButton: document.getElementById("sendButton"),
  evidenceResizeHandle: document.getElementById("evidenceResizeHandle"),
  evidenceDrawer: document.getElementById("evidenceDrawer"),
  evidenceCounter: document.getElementById("evidenceCounter"),
  evidencePrevButton: document.getElementById("evidencePrevButton"),
  evidenceNextButton: document.getElementById("evidenceNextButton"),
  closeEvidenceButton: document.getElementById("closeEvidenceButton"),
  evidenceTabs: document.getElementById("evidenceTabs"),
  evidenceDocBadge: document.getElementById("evidenceDocBadge"),
  evidenceBody: document.getElementById("evidenceBody"),
  copyExcerptButton: document.getElementById("copyExcerptButton"),
  evidenceScrim: document.getElementById("evidenceScrim"),
  traceDialog: document.getElementById("traceDialog"),
  traceOutput: document.getElementById("traceOutput"),
  closeTraceButton: document.getElementById("closeTraceButton"),
  paletteDialog: document.getElementById("paletteDialog"),
  paletteInput: document.getElementById("paletteInput"),
  paletteList: document.getElementById("paletteList"),
  toastRegion: document.getElementById("toastRegion"),
};

function makeId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return window.crypto.randomUUID();
  }
  return `chat-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function createSvg(width, height, viewBox, paths) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", String(width));
  svg.setAttribute("height", String(height));
  svg.setAttribute("viewBox", viewBox);
  svg.setAttribute("fill", "none");
  svg.setAttribute("aria-hidden", "true");
  for (const attrs of paths) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", attrs.tag || "path");
    for (const [key, value] of Object.entries(attrs)) {
      if (key !== "tag") el.setAttribute(key, String(value));
    }
    svg.append(el);
  }
  return svg;
}

function copyText(text, label) {
  const value = String(text || "");
  if (!value) return;
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    navigator.clipboard.writeText(value).then(
      () => showToast(`${label} copied`),
      () => fallbackCopy(value, label),
    );
    return;
  }
  fallbackCopy(value, label);
}

function fallbackCopy(value, label) {
  const area = document.createElement("textarea");
  area.value = value;
  area.setAttribute("readonly", "readonly");
  area.className = "sr-only";
  document.body.append(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  area.remove();
  showToast(ok ? `${label} copied` : `Could not copy ${label}`, ok ? "info" : "error");
}

function newChatRecord(filters = null) {
  const now = new Date().toISOString();
  return {
    id: makeId(),
    title: "New financial analysis",
    createdAt: now,
    updatedAt: now,
    messages: [],
    scope: emptyScope(),
    pending_clarification: null,
    filters: filters || defaultFilters(),
  };
}

function defaultFilters() {
  return {
    index_version: state.catalogue?.default_index || "",
    company: "",
    fiscal_year: "",
    document_type: "",
  };
}

function currentChat() {
  return state.chats.find((chat) => chat.id === state.activeChatId) || null;
}

function normalizeSources(sources) {
  return (Array.isArray(sources) ? sources : []).map((source, index) => ({
    ...source,
    display_id: source.internal_id ? source.id : `S${index + 1}`,
  }));
}

function latestAssistantWithSources(chat) {
  if (!chat) return null;
  for (let i = chat.messages.length - 1; i >= 0; i -= 1) {
    const msg = chat.messages[i];
    if (msg.role === "assistant" && Array.isArray(msg.sources) && msg.sources.length) {
      return msg;
    }
  }
  return null;
}

function latestAssistantWithTrace(chat) {
  if (!chat) return null;
  for (let i = chat.messages.length - 1; i >= 0; i -= 1) {
    const msg = chat.messages[i];
    if (msg.role === "assistant" && msg.trace) return msg;
  }
  return null;
}

function cleanStoredChat(candidate) {
  if (!candidate || typeof candidate !== "object" || !Array.isArray(candidate.messages)) {
    return null;
  }
  const messages = candidate.messages
    .filter((message) => message && ["user", "assistant"].includes(message.role))
    .slice(-MAX_SAVED_MESSAGES)
    .map((message) => ({
      role: message.role,
      content: String(message.content || "").slice(0, 100_000),
      decision: message.decision ? String(message.decision) : undefined,
      sources: storedSources(message),
      answer_format: message.answer_format ? String(message.answer_format) : null,
      trace: message.trace && typeof message.trace === "object" ? message.trace : null,
      metrics: cleanMetrics(message.metrics),
      inherited_fields: Array.isArray(message.inherited_fields) ? message.inherited_fields : [],
    }));
  const filters = candidate.filters && typeof candidate.filters === "object"
    ? {
        index_version: String(candidate.filters.index_version || ""),
        company: String(candidate.filters.company || ""),
        fiscal_year: String(candidate.filters.fiscal_year || ""),
        document_type: String(candidate.filters.document_type || ""),
      }
    : defaultFilters();
  const scope = candidate.scope && typeof candidate.scope === "object"
    ? {
        tickers: Array.isArray(candidate.scope.tickers) ? candidate.scope.tickers : [],
        years: Array.isArray(candidate.scope.years) ? candidate.scope.years : [],
        doc_type: candidate.scope.doc_type || null,
        requested_groups: Array.isArray(candidate.scope.requested_groups) ? candidate.scope.requested_groups : [],
        required_doc_types: Array.isArray(candidate.scope.required_doc_types) ? candidate.scope.required_doc_types : [],
        label: candidate.scope.label ? String(candidate.scope.label) : "",
        complete: Boolean(candidate.scope.complete),
      }
    : emptyScope();
  return {
    id: String(candidate.id || makeId()),
    title: String(candidate.title || "Financial analysis").slice(0, 90),
    createdAt: String(candidate.createdAt || new Date().toISOString()),
    updatedAt: String(candidate.updatedAt || new Date().toISOString()),
    messages,
    scope,
    pending_clarification: cleanPendingClarification(candidate.pending_clarification),
    filters,
  };
}

function loadHistory() {
  try {
    const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    if (Array.isArray(stored)) {
      state.chats = stored.map(cleanStoredChat).filter(Boolean).slice(0, MAX_SAVED_CHATS);
    }
  } catch {
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore storage removal errors in strict contexts.
    }
  }
  if (!state.chats.length) state.chats = [newChatRecord()];
  state.activeChatId = state.chats[0].id;
}

function storedSources(message) {
  const sources = Array.isArray(message.sources) ? message.sources : [];
  const cited = new Set(answerPresentation(message.content, sources).citedIds);
  return sources.filter((source, index) => index < 12 || cited.has(String(source.id).toUpperCase()));
}

function compactForStorage(chat) {
  return {
    ...chat,
    messages: chat.messages.slice(-MAX_SAVED_MESSAGES).map((message) => ({
      ...message,
      sources: storedSources(message).map((source) => ({
        ...source,
        evidence_text: String(source.evidence_text || "").slice(0, 20_000),
      })),
    })),
  };
}

function saveHistory() {
  state.chats.sort((left, right) => String(right.updatedAt).localeCompare(String(left.updatedAt)));
  state.chats = state.chats.slice(0, MAX_SAVED_CHATS);
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.chats.map(compactForStorage)));
  } catch {
    showToast("Chat history could not be saved in this browser.", "error");
  }
  renderHistory();
}

function setOptions(select, items, selectedValue = "") {
  select.replaceChildren();
  for (const item of items) {
    const option = document.createElement("option");
    option.value = item.value;
    option.textContent = item.label;
    select.append(option);
  }
  const valid = items.some((item) => item.value === selectedValue);
  select.value = valid ? selectedValue : (items[0]?.value || "");
}

function moveSegThumb() {
  const track = elements.docSegTrack;
  const thumb = elements.docSegThumb;
  const active = elements.docSegButtons.find((btn) => btn.getAttribute("aria-pressed") === "true");
  if (!track || !thumb || !active) return;
  const trackRect = track.getBoundingClientRect();
  const btnRect = active.getBoundingClientRect();
  if (!trackRect.width || !btnRect.width) return;
  thumb.style.width = `${btnRect.width}px`;
  thumb.style.transform = `translateX(${btnRect.left - trackRect.left - 2}px)`;
}

function syncDocSeg() {
  const current = elements.documentFilter.value;
  const available = new Set([...elements.documentFilter.options].map((opt) => opt.value));
  for (const button of elements.docSegButtons) {
    const value = button.dataset.docSeg;
    const isActive = value === current;
    button.setAttribute("aria-pressed", String(isActive));
    button.disabled = state.busy || !state.catalogue || !available.has(value);
  }
  requestAnimationFrame(moveSegThumb);
}

function closeCompanyMenu({ restoreFocus = false } = {}) {
  elements.companyMenu.hidden = true;
  elements.companyPickerButton.setAttribute("aria-expanded", "false");
  if (restoreFocus) elements.companyPickerButton.focus();
}

function openCompanyMenu({ focusSelected = false } = {}) {
  if (elements.companyPickerButton.disabled) return;
  elements.companyMenu.hidden = false;
  elements.companyPickerButton.setAttribute("aria-expanded", "true");
  if (focusSelected) {
    const selected = elements.companyMenu.querySelector('[aria-selected="true"]');
    (selected || elements.companyMenu.querySelector("button"))?.focus();
  }
}

function selectCompany(value) {
  elements.companyFilter.value = value;
  syncCompanyPicker();
  closeCompanyMenu({ restoreFocus: true });
  elements.companyFilter.dispatchEvent(new Event("change", { bubbles: true }));
}

function syncCompanyPicker() {
  const value = elements.companyFilter.value;
  elements.companySelectedText.textContent = value || "All companies";
  for (const option of elements.companyMenu.querySelectorAll(".company-option")) {
    const selected = option.dataset.value === value;
    option.setAttribute("aria-selected", String(selected));
    const check = option.querySelector(".option-check");
    if (check) check.textContent = selected ? "\u2713" : "";
  }
}

function populateCompanyPicker(companies) {
  elements.companyMenu.replaceChildren();
  const options = [
    { ticker: "", name: "Every indexed company", shortLabel: "All" },
    ...companies.map((company) => ({
      ticker: company.ticker,
      name: company.name,
      shortLabel: company.ticker,
    })),
  ];
  for (const company of options) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "company-option";
    button.setAttribute("role", "option");
    button.dataset.value = company.ticker;
    const ticker = document.createElement("strong");
    ticker.textContent = company.shortLabel;
    const name = document.createElement("small");
    name.textContent = company.name;
    const check = document.createElement("span");
    check.className = "option-check";
    check.setAttribute("aria-hidden", "true");
    button.append(ticker, name, check);
    button.addEventListener("click", () => selectCompany(company.ticker));
    elements.companyMenu.append(button);
  }
  syncCompanyPicker();
}

function selectedIndex() {
  if (!state.catalogue) return null;
  return state.catalogue.indexes.find((item) => item.version === elements.indexFilter.value)
    || state.catalogue.indexes[0]
    || null;
}

function docTypeBadgeInfo(docType) {
  const normalized = String(docType || "").toUpperCase();
  if (normalized === "10K") return { label: "10-K", cls: "badge-10k" };
  if (normalized === "TRANSCRIPT") return { label: "Call", cls: "badge-call" };
  if (normalized === "CALC") return { label: "Calc", cls: "badge-calc" };
  return { label: docType || "Doc", cls: "badge-10k" };
}

function renderCorpusPanel(index) {
  if (!index) return;
  const tickers = index.companies.map((c) => c.ticker);
  const years = index.fiscal_years;
  const yearRange = years.length > 1 ? `FY${years[0]}–${years[years.length - 1]}` : (years[0] ? `FY${years[0]}` : "");
  const parts = [index.version];
  if (tickers.length) parts.push(tickers.join(", "));
  if (yearRange) parts.push(yearRange);
  elements.corpusSummary.textContent = parts.join(" · ");
  elements.corpusDot.classList.remove("error");
  elements.corpusDot.classList.add("ready");
  elements.indexFooterLabel.textContent = index.version;

  // Dynamic Coverage Matrix (zero hardcoded tickers or years)
  elements.coverageTableHead.replaceChildren();
  elements.coverageTableBody.replaceChildren();
  const headRow = document.createElement("tr");
  const companyTh = document.createElement("th");
  companyTh.scope = "col";
  companyTh.textContent = "Company";
  headRow.append(companyTh);
  for (const year of years) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = `FY${year}`;
    headRow.append(th);
  }
  elements.coverageTableHead.append(headRow);

  for (const company of index.companies) {
    const row = document.createElement("tr");
    const nameTd = document.createElement("td");
    const wrap = document.createElement("span");
    wrap.className = "coverage-company";
    const strong = document.createElement("strong");
    strong.textContent = company.ticker;
    const span = document.createElement("span");
    span.textContent = company.name;
    wrap.append(strong, span);
    nameTd.append(wrap);
    row.append(nameTd);

    for (const year of years) {
      const td = document.createElement("td");
      const badges = document.createElement("div");
      badges.className = "coverage-badges";
      for (const docType of index.document_types) {
        const info = docTypeBadgeInfo(docType);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `coverage-cell-btn ${info.cls}`;
        btn.textContent = info.label;
        btn.title = `Lock scope: ${company.ticker} · FY${year} · ${info.label}`;
        btn.addEventListener("click", () => {
          applyScopeSelection(company.ticker, year, docType);
          showToast(`Scope set: ${company.ticker} · FY${year} · ${info.label}`);
          elements.questionInput.focus();
        });
        badges.append(btn);
      }
      td.append(badges);
      row.append(td);
    }
    elements.coverageTableBody.append(row);
  }

  // Dynamic Starter Queries (derived purely from live catalogue)
  elements.promptGrid.replaceChildren();
  const c0 = index.companies[0];
  const c1 = index.companies[1] || c0;
  const y0 = years[0] || "";
  const yLast = years[years.length - 1] || y0;
  const has10k = index.document_types.includes("10K");
  const hasCall = index.document_types.includes("TRANSCRIPT");

  const starters = [];
  if (c0 && y0 && has10k) {
    starters.push({
      prompt: `Summarize ${c0.name}'s ${y0} risk factors from its 10-K.`,
      company: c0.ticker,
      year: y0,
      docType: "10K",
      tag: "10-K Risks",
      cls: "badge-10k",
    });
  }
  if (c1 && yLast && hasCall) {
    starters.push({
      prompt: `What did ${c1.name} management highlight on margins in its ${yLast} earnings call?`,
      company: c1.ticker,
      year: yLast,
      docType: "TRANSCRIPT",
      tag: "Call",
      cls: "badge-call",
    });
  }
  if (c0 && years.length >= 2 && has10k) {
    starters.push({
      prompt: `Compare ${c0.ticker} ${y0} and ${yLast} revenue from the 10-Ks in a table.`,
      company: c0.ticker,
      year: "",
      docType: "10K",
      tag: "YoY Table",
      cls: "badge-calc",
    });
  }
  for (const starter of starters) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "starter-row";
    const text = document.createElement("span");
    text.className = "starter-text";
    text.textContent = starter.prompt;
    const badge = document.createElement("span");
    badge.className = `doc-badge ${starter.cls}`;
    badge.textContent = starter.tag;
    btn.append(text, badge);
    btn.addEventListener("click", () => {
      if (state.busy) return;
      applyScopeSelection(starter.company, starter.year, starter.docType);
      elements.questionInput.value = starter.prompt;
      autoResizeInput();
      elements.questionInput.focus();
    });
    elements.promptGrid.append(btn);
  }
}

function applyScopeSelection(company, year, docType) {
  elements.companyFilter.value = company;
  elements.yearFilter.value = year;
  elements.documentFilter.value = docType;
  syncCompanyPicker();
  syncDocSeg();
  const chat = currentChat();
  if (!chat) return;
  chat.filters = readFilters();
  chat.scope = emptyScope();
  chat.pending_clarification = null;
  chat.updatedAt = new Date().toISOString();
  saveHistory();
}

function populateIndexFilters(desired = null) {
  if (!state.catalogue) return;
  const indexItems = state.catalogue.indexes.map((item) => ({
    value: item.version,
    label: item.version,
  }));
  const indexValue = desired?.index_version || elements.indexFilter.value || state.catalogue.default_index;
  setOptions(elements.indexFilter, indexItems, indexValue);
  elements.indexFilter.disabled = false;
  elements.indexRow.hidden = indexItems.length <= 1;

  const index = selectedIndex();
  if (!index) return;
  setOptions(
    elements.companyFilter,
    [
      { value: "", label: "All companies" },
      ...index.companies.map((company) => ({
        value: company.ticker,
        label: `${company.ticker} · ${company.name}`,
      })),
    ],
    desired?.company || "",
  );
  populateCompanyPicker(index.companies);
  setOptions(
    elements.yearFilter,
    [
      { value: "", label: "All years" },
      ...index.fiscal_years.map((year) => ({ value: year, label: `FY${year}` })),
    ],
    desired?.fiscal_year || "",
  );
  setOptions(
    elements.documentFilter,
    [
      { value: "", label: "10-K and transcript" },
      ...index.document_types.map((docType) => ({
        value: docType,
        label: docType === "10K" ? "Annual 10-K" : "Q4 earnings transcript",
      })),
    ],
    desired?.document_type || "",
  );
  elements.companyFilter.disabled = false;
  elements.companyPickerButton.disabled = false;
  elements.yearFilter.disabled = false;
  elements.documentFilter.disabled = false;
  syncDocSeg();
  renderCorpusPanel(index);
}

function readFilters() {
  return {
    index_version: elements.indexFilter.value,
    company: elements.companyFilter.value,
    fiscal_year: elements.yearFilter.value,
    document_type: elements.documentFilter.value,
  };
}

function handleFilterChange(event) {
  if (event.target === elements.indexFilter) {
    closeCompanyMenu();
    populateIndexFilters({ index_version: elements.indexFilter.value });
  }
  if (event.target === elements.companyFilter) syncCompanyPicker();
  if (event.target === elements.documentFilter) syncDocSeg();
  const chat = currentChat();
  if (!chat) return;
  chat.filters = readFilters();
  chat.scope = emptyScope();
  chat.pending_clarification = null;
  chat.updatedAt = new Date().toISOString();
  saveHistory();
}

function chatHistoryMeta(chat) {
  const parts = [];
  if (chat.scope?.tickers?.length) parts.push(chat.scope.tickers.join("/"));
  else if (chat.filters?.company) parts.push(chat.filters.company);
  const srcMsg = latestAssistantWithSources(chat);
  if (srcMsg) parts.push(`${srcMsg.sources.length} src`);
  else if (!chat.messages.length) parts.push("Empty desk");
  return parts.join(" · ");
}

function renderHistory() {
  elements.historyList.replaceChildren();
  const query = elements.historySearch.value.trim().toLocaleLowerCase();
  const visibleChats = state.chats.filter((chat) => chat.title.toLocaleLowerCase().includes(query));
  elements.historyCount.textContent = String(visibleChats.length);

  if (!visibleChats.length) {
    const empty = document.createElement("li");
    empty.className = "history-empty";
    empty.textContent = "No matching analyses";
    elements.historyList.append(empty);
    return;
  }

  for (const chat of visibleChats) {
    const item = document.createElement("li");
    item.className = `history-item${chat.id === state.activeChatId ? " active" : ""}`;

    const selectButton = document.createElement("button");
    selectButton.type = "button";
    selectButton.className = "history-main";
    selectButton.setAttribute("aria-label", `Open conversation: ${chat.title}`);
    const title = document.createElement("strong");
    title.textContent = chat.title;
    selectButton.append(title);
    const metaText = chatHistoryMeta(chat);
    if (metaText) {
      const meta = document.createElement("span");
      meta.className = "history-meta";
      meta.textContent = metaText;
      selectButton.append(meta);
    }
    selectButton.addEventListener("click", () => activateChat(chat.id));

    const actions = document.createElement("div");
    actions.className = "history-actions";

    const menuButton = document.createElement("button");
    menuButton.type = "button";
    menuButton.className = "history-action";
    menuButton.setAttribute("aria-label", `Conversation actions: ${chat.title}`);
    menuButton.setAttribute("aria-haspopup", "menu");
    menuButton.setAttribute("aria-expanded", "false");
    menuButton.append(createSvg(14, 14, "0 0 16 16", [
      { tag: "circle", cx: 8, cy: 3.5, r: 1.2, fill: "currentColor" },
      { tag: "circle", cx: 8, cy: 8, r: 1.2, fill: "currentColor" },
      { tag: "circle", cx: 8, cy: 12.5, r: 1.2, fill: "currentColor" },
    ]));

    const menu = document.createElement("div");
    menu.className = "history-menu";
    menu.setAttribute("role", "menu");
    menu.hidden = true;

    const renameButton = document.createElement("button");
    renameButton.type = "button";
    renameButton.setAttribute("role", "menuitem");
    renameButton.textContent = "Rename";
    renameButton.addEventListener("click", () => startRenameChat(chat.id, item));

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "delete";
    deleteButton.setAttribute("role", "menuitem");
    deleteButton.textContent = "Delete";
    deleteButton.addEventListener("click", () => deleteChat(chat.id));
    menu.append(renameButton, deleteButton);

    menuButton.addEventListener("click", () => {
      const opening = menu.hidden;
      closeHistoryMenus();
      menu.hidden = !opening;
      menuButton.setAttribute("aria-expanded", String(opening));
      if (opening) renameButton.focus();
    });
    menu.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeHistoryMenus();
        menuButton.focus();
      }
    });

    actions.append(menuButton);
    item.append(selectButton, actions, menu);
    elements.historyList.append(item);
  }
}

function closeHistoryMenus() {
  for (const menu of elements.historyList.querySelectorAll(".history-menu")) menu.hidden = true;
  for (const button of elements.historyList.querySelectorAll('.history-action[aria-expanded="true"]')) {
    button.setAttribute("aria-expanded", "false");
  }
}

function startRenameChat(chatId, item) {
  const chat = state.chats.find((candidate) => candidate.id === chatId);
  if (!chat || item.querySelector(".history-rename")) return;
  closeHistoryMenus();

  const input = document.createElement("input");
  input.className = "history-rename";
  input.type = "text";
  input.maxLength = 90;
  input.value = chat.title;
  input.setAttribute("aria-label", "Conversation name");
  item.append(input);
  input.focus();
  input.select();

  let finished = false;
  const finish = (save) => {
    if (finished) return;
    finished = true;
    const title = input.value.trim();
    if (save && title) {
      chat.title = title;
      chat.updatedAt = new Date().toISOString();
      saveHistory();
      if (chat.id === state.activeChatId) updateHeader(chat);
    } else {
      input.remove();
    }
  };
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      finish(true);
    }
    if (event.key === "Escape") {
      event.preventDefault();
      finish(false);
    }
  });
  input.addEventListener("blur", () => finish(true));
}

function clearRetryState() {
  state.lastAttempt = null;
  elements.retryBar.hidden = true;
}

function activateChat(chatId) {
  if (state.busy) abortRequest();
  const chat = state.chats.find((item) => item.id === chatId);
  if (!chat) return;
  clearRetryState();
  closeEvidenceDrawer({ restoreFocus: false });
  state.activeChatId = chat.id;
  if (state.catalogue) populateIndexFilters(chat.filters);
  renderConversation();
  renderHistory();
  closeMobileSidebar();
}

function createNewChat() {
  if (state.busy) abortRequest();
  clearRetryState();
  closeEvidenceDrawer({ restoreFocus: false });
  elements.historySearch.value = "";
  const chat = newChatRecord(state.catalogue ? defaultFilters() : null);
  state.chats.unshift(chat);
  state.activeChatId = chat.id;
  if (state.catalogue) populateIndexFilters(chat.filters);
  saveHistory();
  renderConversation();
  closeMobileSidebar();
  elements.questionInput.focus();
}

function deleteChat(chatId) {
  const wasActive = state.activeChatId === chatId;
  if (state.lastAttempt?.chatId === chatId) clearRetryState();
  state.chats = state.chats.filter((chat) => chat.id !== chatId);
  if (!state.chats.length) state.chats.push(newChatRecord());
  if (wasActive) {
    state.activeChatId = state.chats[0].id;
    saveHistory();
    activateChat(state.activeChatId);
    return;
  }
  saveHistory();
}

function clearHistory() {
  if (!window.confirm("Clear all locally saved FinRAG conversations?")) return;
  if (state.busy) abortRequest();
  clearRetryState();
  closeEvidenceDrawer({ restoreFocus: false });
  elements.historySearch.value = "";
  const chat = newChatRecord();
  state.chats = [chat];
  state.activeChatId = chat.id;
  saveHistory();
  if (state.catalogue) populateIndexFilters(chat.filters);
  renderConversation();
}

function mountComposer(inEmptyDesk) {
  if (inEmptyDesk) {
    elements.emptyComposerSlot.append(elements.composerForm);
    elements.bottomComposerSlot.hidden = true;
  } else {
    elements.bottomComposerContainer.prepend(elements.composerForm);
    elements.bottomComposerSlot.hidden = false;
  }
  requestAnimationFrame(moveSegThumb);
}

function updateHeader(chat) {
  const hasMessages = Boolean(chat?.messages?.length);
  if (!hasMessages) {
    elements.crumbSection.hidden = true;
    elements.crumbSep.hidden = true;
    elements.conversationTitle.textContent = "New analysis";
  } else {
    const tickers = chat.scope?.tickers?.length
      ? chat.scope.tickers.join(", ")
      : (chat.filters?.company || "");
    if (tickers) {
      elements.crumbSection.textContent = tickers;
      elements.crumbSection.hidden = false;
      elements.crumbSep.hidden = false;
    } else {
      elements.crumbSection.hidden = true;
      elements.crumbSep.hidden = true;
    }
    elements.conversationTitle.textContent = chat.title || "Financial analysis";
  }

  const sourceMsg = latestAssistantWithSources(chat);
  const sourceCount = sourceMsg ? sourceMsg.sources.length : 0;
  elements.evidenceCount.textContent = String(sourceCount);
  elements.evidenceToggleButton.disabled = sourceCount === 0;
  elements.evidenceToggleButton.title = sourceCount
    ? `Toggle Evidence Inspector (${sourceCount} retrieved)`
    : "No sources retrieved yet";
  elements.railSourcesButton.disabled = sourceCount === 0;
  elements.railSourcesButton.title = sourceCount
    ? `Toggle Evidence Inspector (${sourceCount})`
    : "No sources retrieved yet";

  const traceMsg = latestAssistantWithTrace(chat);
  elements.traceTopButton.hidden = !traceMsg;
  elements.traceTopButton.disabled = !traceMsg;
  elements.traceTopButton.title = traceMsg
    ? "Inspect safe workflow trace"
    : "Enable Diagnostics to capture trace";
}

function renderConversation() {
  const chat = currentChat();
  if (!chat) return;
  elements.messages.replaceChildren();
  const hasMessages = chat.messages.length > 0;
  elements.welcomePanel.hidden = hasMessages;
  mountComposer(!hasMessages);
  updateHeader(chat);

  for (const message of chat.messages) {
    elements.messages.append(renderMessage(message));
  }
  syncActiveCitationHighlights();
  requestAnimationFrame(() => {
    elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
  });
}

function answerPresentation(value, sources) {
  const original = String(value || "");
  const availableIds = new Set(sources.map((source) => String(source.id).toUpperCase()));
  const citedIds = [];
  for (const match of original.matchAll(/\[(S\d+)(?::[^\]]+)?\]/gi)) {
    const sourceId = match[1].toUpperCase();
    if (availableIds.has(sourceId) && !citedIds.includes(sourceId)) citedIds.push(sourceId);
  }

  const withoutAppendix = original.replace(/\n{2,}\*\*Sources\*\*\s*\n[\s\S]*$/i, "");
  const displayText = withoutAppendix.replace(/^\s*```(?:markdown|md)\s*\n([\s\S]*?)\n```\s*$/i, "$1")
    .split(/\r?\n/)
    .filter((line) => !/^\s*(?:source|sources|citation|citations)\s*:\s*(?:\[S\d+\]\s*)+\.?\s*$/i.test(line))
    .join("\n")
    .trim();
  const visibleIds = new Set(
    [...displayText.matchAll(/\[(S\d+)\]/gi)].map((match) => match[1].toUpperCase()),
  );
  return { displayText, citedIds, hasVisibleCitations: visibleIds.size > 0 };
}

function createCitationChip(sourceId, sources) {
  const citation = document.createElement("button");
  citation.type = "button";
  citation.className = "citation-chip";
  const source = sources.find((item) => String(item.id).toUpperCase() === sourceId.toUpperCase());
  citation.dataset.sourceId = sourceId.toUpperCase();
  citation.textContent = source?.display_id || sourceId;
  citation.setAttribute("aria-label", `Inspect evidence ${source?.display_id || sourceId}`);
  citation.addEventListener("click", () => openEvidence(sources, sourceId));
  return citation;
}

function formatLatency(milliseconds) {
  if (milliseconds < 1_000) return `${Math.round(milliseconds)} ms`;
  const seconds = milliseconds / 1_000;
  return `${seconds.toFixed(seconds < 10 ? 2 : 1)} s`;
}

function formatEstimatedCost(value) {
  if (value === null) return "Cost unavailable";
  const digits = value >= 0.01 ? 4 : 6;
  return `~$${value.toFixed(digits)}`;
}

function renderMetrics(metrics) {
  const container = document.createElement("div");
  container.className = "response-metrics";
  container.setAttribute("aria-label", "Response performance and estimated token usage");

  const latency = document.createElement("span");
  latency.textContent = formatLatency(metrics.client_latency_ms ?? metrics.latency_ms);
  latency.title = metrics.client_latency_ms === null
    ? "Server request time, including queue wait."
    : `Browser request time, including transfer and stream parsing. Server: ${formatLatency(metrics.latency_ms)}.`;

  const tokens = document.createElement("span");
  tokens.textContent = `${metrics.total_tokens.toLocaleString()} LLM tokens`;
  tokens.title = [
    `${metrics.input_tokens.toLocaleString()} input`,
    `${metrics.cached_input_tokens.toLocaleString()} cached input`,
    `${metrics.output_tokens.toLocaleString()} output`,
    `${metrics.llm_calls.toLocaleString()} model call${metrics.llm_calls === 1 ? "" : "s"}`,
    `${metrics.embedding_input_tokens.toLocaleString()} embedding input tokens`,
  ].join(" · ");

  const cost = document.createElement("span");
  cost.textContent = metrics.total_token_cost_usd === null && metrics.estimated_cost_usd !== null
    ? `LLM ${formatEstimatedCost(metrics.estimated_cost_usd)}`
    : formatEstimatedCost(metrics.total_token_cost_usd);
  cost.title = metrics.total_token_cost_usd === null
    ? "Total token cost is incomplete because some rates or usage are unavailable."
    : `Estimated chat and embedding token cost. Chat: ${formatEstimatedCost(metrics.estimated_cost_usd)}; embeddings: ${formatEstimatedCost(metrics.embedding_cost_usd)}. Provider billing is authoritative.`;

  container.append(latency, tokens, cost);
  return container;
}

function renderMessage(message) {
  const article = document.createElement("article");
  article.className = `message ${message.role}`;

  if (message.role === "user") {
    const eyebrow = document.createElement("div");
    eyebrow.className = "query-eyebrow";
    const label = document.createElement("span");
    label.textContent = "Analysis prompt";
    eyebrow.append(label);
    const body = document.createElement("p");
    body.className = "message-body";
    body.textContent = message.content;
    article.append(eyebrow, body);
    return article;
  }

  const heading = document.createElement("div");
  heading.className = "message-heading";
  const headingLeft = document.createElement("div");
  headingLeft.className = "message-heading-left";

  const decision = document.createElement("span");
  const decisionLabels = {
    answered: "Cited answer",
    clarify: "Needs details",
    insufficient_evidence: "Limited evidence",
    validation_failed: "Answer could not be verified",
    data_unavailable: "Data unavailable",
    scope_conflict: "Scope conflict",
    out_of_scope: "Outside collection",
    error: "Could not complete",
  };
  const warnDecisions = new Set(["clarify", "insufficient_evidence", "scope_conflict", "out_of_scope", "data_unavailable"]);
  const errorDecisions = new Set(["validation_failed", "error"]);
  decision.className = `decision-badge${warnDecisions.has(message.decision) ? " is-warn" : ""}${errorDecisions.has(message.decision) ? " is-error" : ""}`;
  decision.textContent = decisionLabels[message.decision]
    || String(message.decision || "Response").replaceAll("_", " ");
  headingLeft.append(decision);
  heading.append(headingLeft);
  if (message.metrics) heading.append(renderMetrics(message.metrics));
  article.append(heading);

  if (message.inherited_fields?.length) {
    const note = document.createElement("p");
    note.className = "scope-note";
    note.textContent = `Continued from the previous ${message.inherited_fields.join(", ")} scope.`;
    article.append(note);
  }

  const sources = normalizeSources(message.sources);
  if (message.decision === "answered" && !message.answer_format) {
    const note = document.createElement("p");
    note.className = "scope-note";
    note.textContent = "Earlier answer format. Restart FinRAG and ask again to use the updated layout.";
    article.append(note);
  }

  const presentation = answerPresentation(message.content, sources);
  article.append(renderMarkdown(presentation.displayText, sources));

  // Horizontal Source Rail (quick verification entry without blocking modal)
  if (sources.length) {
    const rail = document.createElement("div");
    rail.className = "source-rail";
    const railLabel = document.createElement("span");
    railLabel.className = "source-rail-label";
    railLabel.textContent = presentation.citedIds.length ? "Sources" : "Retrieved";
    rail.append(railLabel);

    const orderedIds = presentation.citedIds.length
      ? presentation.citedIds
      : sources.slice(0, 6).map((source) => String(source.id).toUpperCase());

    for (const sourceId of orderedIds.slice(0, 8)) {
      const source = sources.find((item) => String(item.id).toUpperCase() === sourceId);
      if (!source) continue;
      const badgeInfo = docTypeBadgeInfo(source.doc_type);
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = "source-pill";
      pill.dataset.sourceId = sourceId;
      const idSpan = document.createElement("span");
      idSpan.className = "source-pill-id";
      idSpan.textContent = source.display_id;
      const badge = document.createElement("span");
      badge.className = `doc-badge ${badgeInfo.cls}`;
      badge.textContent = badgeInfo.label;
      const meta = document.createElement("span");
      meta.textContent = [source.ticker, source.fiscal_year].filter(Boolean).join(" ") || "Document";
      pill.append(idSpan, badge, meta);
      pill.addEventListener("click", () => openEvidence(sources, sourceId));
      rail.append(pill);
    }
    article.append(rail);
  }

  // Action bar
  const actions = document.createElement("div");
  actions.className = "message-actions";
  const copyMdButton = document.createElement("button");
  copyMdButton.type = "button";
  copyMdButton.className = "toolbar-button";
  copyMdButton.append(
    createSvg(12, 12, "0 0 16 16", [
      { tag: "rect", x: 5.2, y: 5.2, width: 8.3, height: 8.3, rx: 1.2, stroke: "currentColor", "stroke-width": 1.4 },
      { d: "M10.5 5.2V3.7c0-.7-.5-1.2-1.2-1.2H3.7c-.7 0-1.2.5-1.2 1.2v5.6c0 .7.5 1.2 1.2 1.2h1.5", stroke: "currentColor", "stroke-width": 1.4 },
    ]),
    document.createTextNode("Copy Markdown"),
  );
  copyMdButton.addEventListener("click", () => copyText(presentation.displayText, "Markdown"));
  actions.append(copyMdButton);

  if (sources.length) {
    const inspectButton = document.createElement("button");
    inspectButton.type = "button";
    inspectButton.className = "toolbar-button";
    inspectButton.textContent = `Inspect sources (${presentation.citedIds.length} cited, ${sources.length} retrieved)`;
    inspectButton.addEventListener("click", () => openEvidence(sources));
    actions.append(inspectButton);
  }
  if (message.trace) {
    const traceButton = document.createElement("button");
    traceButton.type = "button";
    traceButton.className = "toolbar-button";
    traceButton.textContent = "Trace";
    traceButton.addEventListener("click", () => openTrace(message.trace));
    actions.append(traceButton);
  }
  article.append(actions);
  return article;
}

function unescapeDisplayText(value) {
  return String(value)
    .replace(/<\/?(?:u|b|strong|em|i)>/gi, "")
    .replaceAll("\\$", "$")
    .replaceAll("\\|", "|");
}

function appendInline(parent, value, sources) {
  const text = unescapeDisplayText(value);
  const sourceIds = new Set(sources.map((source) => String(source.id).toUpperCase()));
  const tokenPattern = /(\\[\\`*_{}\[\]<>|#]|\*\*[^\n]+?\*\*|__(?=\S)[^\n]+?__|`[^`]+`|\*[^*\n]+\*|(?<!\w)_[^_\n]+_(?!\w)|\[(S\d+)\])/gi;
  let cursor = 0;
  for (const match of text.matchAll(tokenPattern)) {
    if (match.index > cursor) parent.append(document.createTextNode(text.slice(cursor, match.index)));
    const token = match[0];
    if (token.startsWith("\\")) {
      parent.append(document.createTextNode(token.slice(1)));
    } else if (token.startsWith("**") || token.startsWith("__")) {
      const strong = document.createElement("strong");
      appendInline(strong, token.slice(2, -2), sources);
      parent.append(strong);
    } else if (token.startsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.append(code);
    } else if (token.startsWith("*") || token.startsWith("_")) {
      const emphasis = document.createElement("em");
      appendInline(emphasis, token.slice(1, -1), sources);
      parent.append(emphasis);
    } else {
      const sourceId = match[2].toUpperCase();
      if (sourceIds.has(sourceId)) {
        parent.append(createCitationChip(sourceId, sources));
      } else {
        parent.append(document.createTextNode(token));
      }
    }
    cursor = match.index + token.length;
  }
  if (cursor < text.length) parent.append(document.createTextNode(text.slice(cursor)));
}

function splitTableRow(line) {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  const cells = [];
  let current = "";
  let escaped = false;
  for (const character of trimmed) {
    if (escaped) {
      current += character;
      escaped = false;
    } else if (character === "\\") {
      escaped = true;
      current += character;
    } else if (character === "|") {
      cells.push(current.trim());
      current = "";
    } else {
      current += character;
    }
  }
  cells.push(current.trim());
  return cells;
}

function isTableSeparator(line) {
  if (!line?.trim().startsWith("|")) return false;
  const cells = splitTableRow(line);
  return cells.length > 1 && cells.every((cell) => /^:?-{3,}:?$/.test(cell.replaceAll(" ", "")));
}

function startsBlock(lines, index) {
  const line = lines[index] || "";
  return /^#{1,6}\s+/.test(line)
    || /^```/.test(line.trim())
    || /^\s*[-*]\s+/.test(line)
    || /^\s*\d+\.\s+/.test(line)
    || /^>\s?/.test(line)
    || (/^\s*\|/.test(line) && isTableSeparator(lines[index + 1]));
}

function isNumericCell(value) {
  const cleaned = unescapeDisplayText(value).replace(/\[(S\d+)\]/gi, "").trim();
  if (!cleaned || cleaned === "—" || cleaned === "-" || cleaned.toLowerCase() === "n/a") return false;
  return /^[+\-\u2212($]*\d[\d,.\s%$€£¥)bpsx]*$/i.test(cleaned);
}

function csvCell(value) {
  const text = unescapeDisplayText(value).replace(/\*\*/g, "").trim();
  return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function tableToCsv(headers, rows) {
  const all = [headers, ...rows];
  return all.map((row) => row.map(csvCell).join(",")).join("\n");
}

function renderMarkdown(value, sources) {
  const container = document.createElement("div");
  container.className = "markdown-body";
  const lines = String(value || "").replaceAll("\r\n", "\n").replaceAll("\r", "\n").split("\n");
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }

    if (line.trim().startsWith("```")) {
      const codeLines = [];
      index += 1;
      while (index < lines.length && !lines[index].trim().startsWith("```")) {
        codeLines.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      code.textContent = unescapeDisplayText(codeLines.join("\n"));
      pre.append(code);
      container.append(pre);
      continue;
    }

    const headingMatch = /^(#{1,6})\s+(.+)$/.exec(line);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const heading = document.createElement(`h${level}`);
      appendInline(heading, headingMatch[2], sources);
      container.append(heading);
      index += 1;
      continue;
    }

    if (/^\s*\|/.test(line) && isTableSeparator(lines[index + 1])) {
      const headerCells = splitTableRow(line);
      index += 2;
      const rows = [];
      while (index < lines.length && /^\s*\|/.test(lines[index])) {
        const cells = splitTableRow(lines[index]);
        while (cells.length < headerCells.length) cells.push("");
        rows.push(cells);
        index += 1;
      }

      const numericCols = headerCells.map((_, colIdx) => {
        const vals = rows.map((row) => row[colIdx] || "").filter((v) => v.trim() && v.trim() !== "—");
        return vals.length > 0 && vals.filter(isNumericCell).length >= Math.ceil(vals.length * 0.6);
      });

      const card = document.createElement("div");
      card.className = "table-card";

      const toolbar = document.createElement("div");
      toolbar.className = "table-toolbar";
      const toolbarLabel = document.createElement("span");
      toolbarLabel.className = "table-toolbar-label";
      toolbarLabel.textContent = `${rows.length} row${rows.length === 1 ? "" : "s"}`;
      const csvButton = document.createElement("button");
      csvButton.type = "button";
      csvButton.className = "table-copy-btn";
      csvButton.append(
        createSvg(12, 12, "0 0 16 16", [
          { tag: "rect", x: 5.2, y: 5.2, width: 8.3, height: 8.3, rx: 1.2, stroke: "currentColor", "stroke-width": 1.4 },
          { d: "M10.5 5.2V3.7c0-.7-.5-1.2-1.2-1.2H3.7c-.7 0-1.2.5-1.2 1.2v5.6c0 .7.5 1.2 1.2 1.2h1.5", stroke: "currentColor", "stroke-width": 1.4 },
        ]),
        document.createTextNode("Copy CSV"),
      );
      csvButton.addEventListener("click", () => copyText(tableToCsv(headerCells, rows), "CSV"));
      toolbar.append(toolbarLabel, csvButton);

      const wrapper = document.createElement("div");
      wrapper.className = "table-scroll";
      wrapper.tabIndex = 0;
      wrapper.setAttribute("role", "region");
      wrapper.setAttribute("aria-label", "Financial data table");
      const table = document.createElement("table");
      const thead = document.createElement("thead");
      const headerRow = document.createElement("tr");
      headerCells.forEach((cellValue, colIdx) => {
        const cell = document.createElement("th");
        cell.scope = "col";
        if (numericCols[colIdx]) cell.className = "is-numeric";
        appendInline(cell, cellValue, sources);
        headerRow.append(cell);
      });
      thead.append(headerRow);
      const tbody = document.createElement("tbody");
      for (const rowValues of rows) {
        const row = document.createElement("tr");
        rowValues.forEach((cellValue, colIdx) => {
          const cell = document.createElement("td");
          if (numericCols[colIdx]) cell.className = "is-numeric";
          appendInline(cell, cellValue, sources);
          row.append(cell);
        });
        tbody.append(row);
      }
      table.append(thead, tbody);
      wrapper.append(table);
      card.append(toolbar, wrapper);
      container.append(card);
      continue;
    }

    const unordered = /^\s*[-*]\s+(.+)$/.exec(line);
    const ordered = /^\s*\d+\.\s+(.+)$/.exec(line);
    if (unordered || ordered) {
      const list = document.createElement(unordered ? "ul" : "ol");
      const pattern = unordered ? /^\s*[-*]\s+(.+)$/ : /^\s*\d+\.\s+(.+)$/;
      while (index < lines.length) {
        const itemMatch = pattern.exec(lines[index]);
        if (!itemMatch) break;
        const item = document.createElement("li");
        appendInline(item, itemMatch[1], sources);
        list.append(item);
        index += 1;
        let nextItem = index;
        while (nextItem < lines.length && !lines[nextItem].trim()) nextItem += 1;
        if (nextItem < lines.length && pattern.test(lines[nextItem])) {
          index = nextItem;
        }
      }
      container.append(list);
      continue;
    }

    if (/^>\s?/.test(line)) {
      const quote = document.createElement("blockquote");
      const quoteLines = [];
      while (index < lines.length && /^>\s?/.test(lines[index])) {
        quoteLines.push(lines[index].replace(/^>\s?/, ""));
        index += 1;
      }
      appendInline(quote, quoteLines.join(" "), sources);
      container.append(quote);
      continue;
    }

    const paragraphLines = [line];
    index += 1;
    while (index < lines.length && lines[index].trim() && !startsBlock(lines, index)) {
      paragraphLines.push(lines[index]);
      index += 1;
    }
    const paragraph = document.createElement("p");
    appendInline(paragraph, paragraphLines.join(" "), sources);
    container.append(paragraph);
  }
  return container;
}

/* =========================================================================
   EVIDENCE INSPECTOR DRAWER (ON-DEMAND, RESIZABLE, BOTTOM SHEET ON MOBILE)
   ========================================================================= */

function sourceTitle(source) {
  const docType = source.doc_type === "10K" ? "10-K" : (source.doc_type === "TRANSCRIPT" ? "Transcript" : (source.doc_type || "Document"));
  return `${source.display_id || source.id} · ${source.ticker || "Unknown"} ${source.fiscal_year || ""} ${docType}`.trim();
}

function syncActiveCitationHighlights() {
  const activeId = state.drawerOpen && state.activeSourceId ? state.activeSourceId.toUpperCase() : "";
  for (const el of elements.messages.querySelectorAll(".citation-chip, .source-pill")) {
    el.classList.toggle("is-active", Boolean(activeId && el.dataset.sourceId === activeId));
  }
}

function renderEvidenceDrawer() {
  const sources = state.drawerSources;
  elements.evidenceTabs.replaceChildren();
  elements.evidenceBody.replaceChildren();

  if (!sources.length) {
    elements.evidenceCounter.textContent = "0 / 0";
    elements.evidenceDocBadge.hidden = true;
    elements.copyExcerptButton.disabled = true;
    elements.evidencePrevButton.disabled = true;
    elements.evidenceNextButton.disabled = true;
    const empty = document.createElement("p");
    empty.className = "empty-dialog";
    empty.textContent = "No evidence sources were returned for this response.";
    elements.evidenceBody.append(empty);
    return;
  }

  let activeIdx = sources.findIndex((s) => String(s.id).toUpperCase() === String(state.activeSourceId || "").toUpperCase());
  if (activeIdx < 0) {
    activeIdx = 0;
    state.activeSourceId = String(sources[0].id).toUpperCase();
  }
  const source = sources[activeIdx];
  const badgeInfo = docTypeBadgeInfo(source.doc_type);

  elements.evidenceCounter.textContent = `${activeIdx + 1} / ${sources.length}`;
  elements.evidenceDocBadge.textContent = badgeInfo.label;
  elements.evidenceDocBadge.className = `doc-badge ${badgeInfo.cls}`;
  elements.evidenceDocBadge.hidden = false;
  elements.copyExcerptButton.disabled = !source.evidence_text;
  elements.evidencePrevButton.disabled = sources.length <= 1;
  elements.evidenceNextButton.disabled = sources.length <= 1;

  sources.forEach((item, index) => {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = `drawer-tab${index === activeIdx ? " is-active" : ""}`;
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-selected", String(index === activeIdx));
    tab.textContent = item.display_id || item.id;
    tab.addEventListener("click", () => {
      state.activeSourceId = String(item.id).toUpperCase();
      renderEvidenceDrawer();
      syncActiveCitationHighlights();
    });
    elements.evidenceTabs.append(tab);
  });

  const detail = document.createElement("div");
  detail.className = "evidence-detail";

  const title = document.createElement("h3");
  title.className = "evidence-title";
  title.textContent = sourceTitle(source);

  const metadata = document.createElement("div");
  metadata.className = "source-metadata";
  const values = [
    source.section,
    source.pdf_page && source.pdf_page !== "not available" ? `Page ${source.pdf_page}` : null,
    source.call_date ? `Call ${source.call_date}` : null,
    source.fiscal_period,
    source.speaker ? `${source.speaker}${source.speaker_role ? ` · ${source.speaker_role}` : ""}` : null,
    source.source,
  ].filter(Boolean);
  for (const value of values) {
    const chip = document.createElement("span");
    chip.textContent = String(value);
    metadata.append(chip);
  }

  const excerpt = document.createElement("pre");
  excerpt.className = "evidence-excerpt";
  excerpt.textContent = String(source.evidence_text || "Evidence text unavailable.");

  detail.append(title, metadata, excerpt);
  elements.evidenceBody.append(detail);
  elements.evidenceBody.scrollTop = 0;

  const activeTab = elements.evidenceTabs.querySelector(".drawer-tab.is-active");
  activeTab?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

function openEvidence(sources, targetId = null) {
  if (!sources?.length) {
    showToast("No evidence sources available for this view.");
    return;
  }
  state.drawerSources = sources;
  state.activeSourceId = targetId
    ? String(targetId).toUpperCase()
    : String(sources[0].id).toUpperCase();

  if (!state.drawerOpen) {
    state.lastFocusBeforeDrawer = document.activeElement;
    state.drawerOpen = true;
    elements.evidenceDrawer.hidden = false;
    elements.evidenceResizeHandle.hidden = false;
    elements.evidenceScrim.hidden = false;
    elements.evidenceDrawer.style.width = `${state.drawerWidth}px`;
    elements.evidenceDrawer.style.flexBasis = `${state.drawerWidth}px`;
    elements.evidenceToggleButton.setAttribute("aria-expanded", "true");

    const width = window.innerWidth;
    if (width > MOBILE_SIDEBAR_BREAKPOINT && width < AUTO_COLLAPSE_BREAKPOINT && !state.sidebarCollapsed) {
      state.railAutoCollapsed = true;
      setSidebarCollapsed(true, { persist: false });
    }
  }
  renderEvidenceDrawer();
  syncActiveCitationHighlights();
  requestAnimationFrame(moveSegThumb);
}

function closeEvidenceDrawer({ restoreFocus = true } = {}) {
  if (!state.drawerOpen) return;
  state.drawerOpen = false;
  elements.evidenceDrawer.hidden = true;
  elements.evidenceResizeHandle.hidden = true;
  elements.evidenceScrim.hidden = true;
  elements.evidenceToggleButton.setAttribute("aria-expanded", "false");

  if (state.railAutoCollapsed) {
    state.railAutoCollapsed = false;
    setSidebarCollapsed(false, { persist: false });
  }
  syncActiveCitationHighlights();
  if (restoreFocus && state.lastFocusBeforeDrawer && typeof state.lastFocusBeforeDrawer.focus === "function") {
    state.lastFocusBeforeDrawer.focus();
  }
  state.lastFocusBeforeDrawer = null;
  requestAnimationFrame(moveSegThumb);
}

function toggleEvidenceForCurrentChat() {
  if (state.drawerOpen) {
    closeEvidenceDrawer();
    return;
  }
  const msg = latestAssistantWithSources(currentChat());
  if (!msg) return;
  openEvidence(normalizeSources(msg.sources));
}

function stepEvidenceSource(delta) {
  if (!state.drawerSources.length) return;
  const idx = state.drawerSources.findIndex(
    (s) => String(s.id).toUpperCase() === String(state.activeSourceId || "").toUpperCase(),
  );
  const next = (Math.max(0, idx) + delta + state.drawerSources.length) % state.drawerSources.length;
  state.activeSourceId = String(state.drawerSources[next].id).toUpperCase();
  renderEvidenceDrawer();
  syncActiveCitationHighlights();
}

function openTrace(trace) {
  elements.traceOutput.textContent = JSON.stringify(trace, null, 2);
  if (!elements.traceDialog.open) elements.traceDialog.showModal();
}

function showToast(message, type = "info") {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  elements.toastRegion.append(toast);
  window.setTimeout(() => toast.remove(), 4_000);
}

/* =========================================================================
   LIVE SSE PIPELINE STEPPER
   ========================================================================= */

function renderStepper(activeKey) {
  const activeIdx = Math.max(0, STAGE_SEQUENCE.findIndex((step) => step.key === activeKey));
  elements.stepperList.replaceChildren();
  STAGE_SEQUENCE.forEach((step, index) => {
    const li = document.createElement("li");
    const isDone = index < activeIdx;
    const isActive = index === activeIdx;
    li.className = `stepper-item${isDone ? " is-done" : ""}${isActive ? " is-active" : ""}`;

    const indicator = document.createElement("span");
    indicator.className = "step-indicator";
    if (isDone) {
      indicator.append(createSvg(14, 14, "0 0 16 16", [
        { d: "M3.5 8.5 6.5 11.5 12.5 5", stroke: "currentColor", "stroke-width": 1.9, "stroke-linecap": "round", "stroke-linejoin": "round" },
      ]));
      indicator.firstChild.classList.add("check-draw");
    } else if (isActive) {
      const spinner = document.createElement("span");
      spinner.className = "step-spinner";
      indicator.append(spinner);
    } else {
      const dot = document.createElement("span");
      dot.className = "step-dot";
      indicator.append(dot);
    }

    const label = document.createElement("span");
    label.textContent = step.label;
    li.append(indicator, label);
    elements.stepperList.append(li);
  });
}

function stopStageTimer() {
  if (state.stageTimerId) {
    window.clearInterval(state.stageTimerId);
    state.stageTimerId = null;
  }
}

function startStageTimer() {
  stopStageTimer();
  state.stageStartedAt = performance.now();
  elements.stageTimer.textContent = "0.0s";
  state.stageTimerId = window.setInterval(() => {
    const elapsed = (performance.now() - state.stageStartedAt) / 1000;
    elements.stageTimer.textContent = `${elapsed.toFixed(1)}s`;
  }, 100);
}

function setBusy(busy, stage = "Preparing analysis…") {
  state.busy = busy;
  elements.stageBar.hidden = !busy;
  elements.stageText.textContent = stage;
  if (busy) {
    state.stageKey = "request_validated";
    renderStepper(state.stageKey);
    startStageTimer();
    requestAnimationFrame(() => {
      elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
    });
  } else {
    stopStageTimer();
  }
  elements.sendButton.disabled = busy || !elements.questionInput.value.trim() || !state.catalogue;
  elements.questionInput.disabled = busy;
  for (const select of [elements.indexFilter, elements.companyFilter, elements.yearFilter, elements.documentFilter]) {
    select.disabled = busy || !state.catalogue;
  }
  elements.companyPickerButton.disabled = busy || !state.catalogue;
  syncDocSeg();
  if (busy) closeCompanyMenu();
}

function setStage(stage) {
  const labels = {
    request_validated: "Scope controls validated",
    finrag_pipeline: "Retrieving grounded evidence…",
    response_ready: "Verifying citations and preparing memo…",
  };
  if (STAGE_SEQUENCE.some((item) => item.key === stage.stage)) {
    state.stageKey = stage.stage;
    renderStepper(stage.stage);
  }
  elements.stageText.textContent = labels[stage.stage] || stage.message || "Processing…";
}

function autoResizeInput() {
  const input = elements.questionInput;
  input.style.height = "auto";
  const next = Math.min(input.scrollHeight, 180);
  input.style.height = `${Math.max(44, next)}px`;
  input.style.overflowY = input.scrollHeight > 180 ? "auto" : "hidden";
  elements.sendButton.disabled = state.busy || !input.value.trim() || !state.catalogue;
}

class ApiClientError extends Error {
  constructor(message, details = null) {
    super(message);
    this.name = "ApiClientError";
    this.details = details;
  }
}

async function httpError(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    // Status code is enough to build a safe message.
  }
  const error = payload?.error;
  const reference = error?.trace_id ? ` Reference: ${error.trace_id}.` : "";
  return new ApiClientError(`${error?.message || `Request failed (${response.status}).`}${reference}`, error);
}

function parseEventFrame(frame) {
  let event = "message";
  const dataLines = [];
  for (const line of frame.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) event = line.slice(6).trim();
    if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
  }
  if (!dataLines.length) return null;
  try {
    return { event, data: JSON.parse(dataLines.join("\n")) };
  } catch {
    throw new ApiClientError("Received a malformed response event from the server.");
  }
}

async function streamChat(payload, signal) {
  const started = performance.now();
  const response = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) throw await httpError(response);
  if (!response.body) throw new ApiClientError("This browser cannot read the response stream.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult = null;

  const handleFrame = (frame) => {
    if (!frame.trim() || frame.trimStart().startsWith(":")) return;
    const parsed = parseEventFrame(frame);
    if (parsed?.event === "stage") setStage(parsed.data);
    if (parsed?.event === "result") finalResult = parsed.data;
    if (parsed?.event === "error") {
      const error = parsed.data?.error;
      const reference = error?.trace_id ? ` Reference: ${error.trace_id}.` : "";
      throw new ApiClientError(`${error?.message || "The stream failed."}${reference}`, error);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    buffer = buffer.replaceAll("\r\n", "\n");
    let boundary = buffer.indexOf("\n\n");
    while (boundary >= 0) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      handleFrame(frame);
      boundary = buffer.indexOf("\n\n");
    }
    if (done) {
      handleFrame(buffer);
      break;
    }
  }
  if (!finalResult) throw new ApiClientError("The response ended before a final result arrived.");
  finalResult.metrics = { ...finalResult.metrics, client_latency_ms: performance.now() - started };
  return finalResult;
}

function requestPayload(question, chat, history) {
  const filters = readFilters();
  return {
    index_version: filters.index_version,
    conversation_id: chat.id,
    question,
    history: history.slice(-24).map((message) => ({
      role: message.role,
      content: message.content,
    })),
    previous_scope: {
      tickers: chat.scope?.tickers || [],
      years: chat.scope?.years || [],
      doc_type: chat.scope?.doc_type || null,
      requested_groups: chat.scope?.requested_groups || [],
      required_doc_types: chat.scope?.required_doc_types || [],
    },
    pending_clarification: cleanPendingClarification(chat.pending_clarification),
    filters: {
      company: filters.company || null,
      fiscal_year: filters.fiscal_year || null,
      document_type: filters.document_type || null,
    },
    include_trace: Boolean(state.catalogue?.trace_available && elements.traceToggle.checked),
  };
}

async function submitQuestion(question, { retry = false } = {}) {
  const normalized = String(question || "").trim();
  if (!normalized || state.busy || !state.catalogue) return;
  const chat = currentChat();
  if (!chat) return;

  const history = retry && state.lastAttempt
    ? state.lastAttempt.history
    : chat.messages.map((message) => ({ role: message.role, content: message.content }));
  const payload = retry && state.lastAttempt
    ? state.lastAttempt.payload
    : requestPayload(normalized, chat, history);

  if (!retry) {
    chat.messages.push({ role: "user", content: normalized });
    if (chat.messages.filter((message) => message.role === "user").length === 1) {
      chat.title = normalized.length > 76 ? `${normalized.slice(0, 75)}…` : normalized;
    }
    chat.filters = readFilters();
    chat.updatedAt = new Date().toISOString();
    state.lastAttempt = { chatId: chat.id, question: normalized, history, payload };
    elements.questionInput.value = "";
    autoResizeInput();
    saveHistory();
    renderConversation();
  }

  elements.retryBar.hidden = true;
  state.controller = new AbortController();
  setBusy(true, "Connecting to FinRAG pipeline…");
  try {
    const result = await streamChat(payload, state.controller.signal);
    const targetChat = state.chats.find((item) => item.id === (state.lastAttempt?.chatId || chat.id));
    if (!targetChat) return;
    targetChat.messages.push({
      role: "assistant",
      content: String(result.answer || ""),
      decision: String(result.decision || "response"),
      answer_format: result.answer_format || null,
      sources: Array.isArray(result.sources) ? result.sources : [],
      trace: result.trace || null,
      metrics: cleanMetrics(result.metrics),
      inherited_fields: Array.isArray(result.inherited_fields) ? result.inherited_fields : [],
    });
    targetChat.pending_clarification = cleanPendingClarification(result.pending_clarification);
    const scopeDecisions = new Set(["answered", "insufficient_evidence", "validation_failed"]);
    if (result.scope?.complete && scopeDecisions.has(result.decision)) targetChat.scope = result.scope;
    targetChat.updatedAt = new Date().toISOString();
    state.lastAttempt = null;
    saveHistory();
    if (targetChat.id === state.activeChatId) renderConversation();
  } catch (error) {
    if (error.name === "AbortError") {
      showToast("Request stopped.");
    } else {
      if (
        error.details?.code === "invalid_scope"
        && String(error.details?.message || "").includes("pending_clarification")
      ) {
        chat.pending_clarification = null;
        if (state.lastAttempt?.payload) state.lastAttempt.payload.pending_clarification = null;
        saveHistory();
      }
      showToast(error.message || "The request could not be completed.", "error");
      elements.retryBar.hidden = false;
    }
  } finally {
    state.controller = null;
    setBusy(false);
    elements.questionInput.focus();
  }
}

function abortRequest() {
  state.controller?.abort();
}

function retryLastRequest() {
  if (!state.lastAttempt || state.busy) return;
  if (state.lastAttempt.chatId !== state.activeChatId) activateChat(state.lastAttempt.chatId);
  submitQuestion(state.lastAttempt.question, { retry: true });
}

/* =========================================================================
   THEME, SIDEBAR & COMMAND PALETTE
   ========================================================================= */

function applyTheme(theme) {
  const allowed = new Set(["system", "light", "dark"]);
  state.theme = allowed.has(theme) ? theme : "system";
  document.documentElement.dataset.theme = state.theme;
  safeStorageSet(THEME_KEY, state.theme);

  elements.themeIconSystem.hidden = state.theme !== "system";
  elements.themeIconLight.hidden = state.theme !== "light";
  elements.themeIconDark.hidden = state.theme !== "dark";

  const labels = { system: "System", light: "Paper Light", dark: "Graphite Dark" };
  elements.themeButton.setAttribute("aria-label", `${labels[state.theme]} theme. Choose color theme`);
  elements.themeButton.title = `${labels[state.theme]} theme`;
  for (const button of elements.themeChoices) {
    const active = button.dataset.themeChoice === state.theme;
    button.classList.toggle("active", active);
    button.setAttribute("aria-checked", String(active));
  }
}

function closeThemeMenu({ restoreFocus = false } = {}) {
  elements.themeMenu.hidden = true;
  elements.themeButton.setAttribute("aria-expanded", "false");
  if (restoreFocus) elements.themeButton.focus();
}

function toggleThemeMenu() {
  const opening = elements.themeMenu.hidden;
  elements.themeMenu.hidden = !opening;
  elements.themeButton.setAttribute("aria-expanded", String(opening));
  if (opening) elements.themeMenu.querySelector("button.active")?.focus();
}

function setSidebarCollapsed(collapsed, { persist = true } = {}) {
  state.sidebarCollapsed = collapsed;
  elements.appShell.classList.toggle("sidebar-collapsed", collapsed);
  elements.collapseSidebar.setAttribute("aria-expanded", String(!collapsed));
  elements.expandSidebarButton.setAttribute("aria-expanded", String(collapsed));
  elements.brandButton.title = collapsed ? "Expand sidebar" : "FinRAG";
  elements.brandButton.setAttribute("aria-label", collapsed ? "Expand sidebar" : "FinRAG");
  if (persist) {
    state.railAutoCollapsed = false;
    safeStorageSet(SIDEBAR_KEY, String(collapsed));
  }
  requestAnimationFrame(moveSegThumb);
}

function openMobileSidebar() {
  document.body.classList.add("sidebar-open");
  elements.mobileMenuButton.setAttribute("aria-expanded", "true");
}

function closeMobileSidebar() {
  document.body.classList.remove("sidebar-open");
  elements.mobileMenuButton.setAttribute("aria-expanded", "false");
}

function buildPaletteCommands() {
  const commands = [
    { label: "New analysis", hint: "Reset", run: createNewChat },
    { label: state.sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar", hint: "Layout", run: () => setSidebarCollapsed(!state.sidebarCollapsed) },
  ];
  const srcMsg = latestAssistantWithSources(currentChat());
  if (srcMsg) {
    commands.push({
      label: state.drawerOpen ? "Close Evidence Inspector" : "Open Evidence Inspector",
      hint: `${srcMsg.sources.length} src`,
      run: toggleEvidenceForCurrentChat,
    });
  }
  const traceMsg = latestAssistantWithTrace(currentChat());
  if (traceMsg) {
    commands.push({ label: "Inspect workflow trace", hint: "Diag", run: () => openTrace(traceMsg.trace) });
  }
  commands.push(
    { label: "Theme: System", hint: "Theme", run: () => applyTheme("system") },
    { label: "Theme: Paper Light", hint: "Theme", run: () => applyTheme("light") },
    { label: "Theme: Graphite Dark", hint: "Theme", run: () => applyTheme("dark") },
  );
  const index = selectedIndex();
  if (index) {
    for (const company of index.companies) {
      commands.push({
        label: `Filter scope: ${company.ticker} (${company.name})`,
        hint: "Scope",
        run: () => {
          applyScopeSelection(company.ticker, elements.yearFilter.value, elements.documentFilter.value);
          showToast(`Scope set: ${company.ticker}`);
        },
      });
    }
  }
  for (const chat of state.chats.slice(0, 6)) {
    if (chat.id === state.activeChatId) continue;
    commands.push({
      label: `Open: ${chat.title}`,
      hint: "History",
      run: () => activateChat(chat.id),
    });
  }
  return commands;
}

function renderPalette() {
  const query = elements.paletteInput.value.trim().toLocaleLowerCase();
  const matches = buildPaletteCommands().filter((cmd) => cmd.label.toLocaleLowerCase().includes(query));
  state.paletteCommands = matches;
  elements.paletteList.replaceChildren();
  if (!matches.length) {
    const empty = document.createElement("li");
    empty.className = "empty-dialog";
    empty.textContent = "No matching commands";
    elements.paletteList.append(empty);
    return;
  }
  state.paletteIndex = Math.max(0, Math.min(state.paletteIndex, matches.length - 1));
  matches.forEach((cmd, index) => {
    const li = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = `palette-item${index === state.paletteIndex ? " is-selected" : ""}`;
    button.setAttribute("role", "option");
    button.setAttribute("aria-selected", String(index === state.paletteIndex));
    const label = document.createElement("span");
    label.textContent = cmd.label;
    const hint = document.createElement("span");
    hint.className = "palette-hint";
    hint.textContent = cmd.hint;
    button.append(label, hint);
    button.addEventListener("mouseenter", () => {
      state.paletteIndex = index;
      renderPalette();
    });
    button.addEventListener("click", () => {
      elements.paletteDialog.close();
      cmd.run();
    });
    li.append(button);
    elements.paletteList.append(li);
  });
}

function openPalette() {
  closeCompanyMenu();
  closeThemeMenu();
  closeHistoryMenus();
  elements.paletteInput.value = "";
  state.paletteIndex = 0;
  renderPalette();
  if (!elements.paletteDialog.open) elements.paletteDialog.showModal();
  elements.paletteInput.focus();
}

/* =========================================================================
   SERVER BOOT & EVENT WIRING
   ========================================================================= */

async function loadServerState() {
  try {
    const [healthResponse, catalogueResponse] = await Promise.all([
      fetch("/api/health", { headers: { Accept: "application/json" } }),
      fetch("/api/catalogue", { headers: { Accept: "application/json" } }),
    ]);
    if (!healthResponse.ok) throw await httpError(healthResponse);
    if (!catalogueResponse.ok) throw await httpError(catalogueResponse);
    const [health, catalogue] = await Promise.all([healthResponse.json(), catalogueResponse.json()]);
    if (!Array.isArray(catalogue.indexes) || !catalogue.indexes.length) {
      throw new ApiClientError("No indexes are available.");
    }
    state.catalogue = catalogue;
    elements.healthDot.classList.remove("error");
    elements.healthDot.classList.add("ready");
    elements.healthDotCompact.classList.remove("error");
    elements.healthDotCompact.classList.add("ready");
    elements.healthText.textContent = health.service_ready ? "Ready" : "Starting";
    const statusTitle = health.service_ready
      ? `Index ${catalogue.default_index} · Ready`
      : `Index ${catalogue.default_index} · Starting`;
    elements.sidebarFooter.title = statusTitle;
    elements.traceControl.hidden = !catalogue.trace_available;

    for (const chat of state.chats) {
      if (!catalogue.indexes.some((index) => index.version === chat.filters.index_version)) {
        chat.filters = { ...chat.filters, index_version: catalogue.default_index };
        chat.scope = emptyScope();
        chat.pending_clarification = null;
      }
    }
    populateIndexFilters(currentChat()?.filters || defaultFilters());
    renderConversation();
    saveHistory();
    autoResizeInput();
  } catch (error) {
    elements.healthDot.classList.remove("ready");
    elements.healthDot.classList.add("error");
    elements.healthDotCompact.classList.remove("ready");
    elements.healthDotCompact.classList.add("error");
    elements.healthText.textContent = "Offline";
    elements.indexFooterLabel.textContent = "Unavailable";
    elements.corpusDot.classList.remove("ready");
    elements.corpusDot.classList.add("error");
    elements.corpusSummary.textContent = "API unavailable";
    elements.sidebarFooter.title = "FinRAG could not connect to the API";
    showToast(error.message || "FinRAG could not connect to the API.", "error");
  }
}

function setupDrawerResize() {
  const handle = elements.evidenceResizeHandle;
  let dragging = false;
  let startX = 0;
  let startWidth = state.drawerWidth;

  const onMove = (event) => {
    if (!dragging) return;
    const maxWidth = Math.min(540, Math.floor(window.innerWidth * 0.48));
    state.drawerWidth = Math.max(300, Math.min(maxWidth, startWidth + (startX - event.clientX)));
    elements.evidenceDrawer.style.width = `${state.drawerWidth}px`;
    elements.evidenceDrawer.style.flexBasis = `${state.drawerWidth}px`;
  };

  const stop = () => {
    if (!dragging) return;
    dragging = false;
    handle.classList.remove("is-dragging");
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", stop);
    window.removeEventListener("pointercancel", stop);
    requestAnimationFrame(moveSegThumb);
  };

  handle.addEventListener("pointerdown", (event) => {
    if (!state.drawerOpen) return;
    dragging = true;
    startX = event.clientX;
    startWidth = elements.evidenceDrawer.getBoundingClientRect().width;
    handle.classList.add("is-dragging");
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
  });
}

function bindEvents() {
  elements.newChatButton.addEventListener("click", createNewChat);
  elements.clearHistoryButton.addEventListener("click", clearHistory);
  elements.historySearch.addEventListener("input", renderHistory);
  elements.collapseSidebar.addEventListener("click", () => setSidebarCollapsed(true));
  elements.expandSidebarButton.addEventListener("click", () => setSidebarCollapsed(false));
  elements.brandButton.addEventListener("click", () => {
    if (state.sidebarCollapsed) setSidebarCollapsed(false);
  });
  elements.railSearchButton.addEventListener("click", openPalette);
  elements.railHistoryButton.addEventListener("click", () => setSidebarCollapsed(false));
  elements.railSourcesButton.addEventListener("click", toggleEvidenceForCurrentChat);
  elements.mobileMenuButton.addEventListener("click", openMobileSidebar);
  elements.sidebarScrim.addEventListener("click", closeMobileSidebar);

  elements.themeButton.addEventListener("click", toggleThemeMenu);
  elements.themeMenu.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeThemeMenu({ restoreFocus: true });
    }
  });
  for (const button of elements.themeChoices) {
    button.addEventListener("click", () => {
      applyTheme(button.dataset.themeChoice);
      closeThemeMenu({ restoreFocus: true });
    });
  }

  elements.traceTopButton.addEventListener("click", () => {
    const msg = latestAssistantWithTrace(currentChat());
    if (msg?.trace) openTrace(msg.trace);
  });
  elements.evidenceToggleButton.addEventListener("click", toggleEvidenceForCurrentChat);
  elements.evidencePrevButton.addEventListener("click", () => stepEvidenceSource(-1));
  elements.evidenceNextButton.addEventListener("click", () => stepEvidenceSource(1));
  elements.closeEvidenceButton.addEventListener("click", () => closeEvidenceDrawer());
  elements.evidenceScrim.addEventListener("click", () => closeEvidenceDrawer());
  elements.copyExcerptButton.addEventListener("click", () => {
    const src = state.drawerSources.find(
      (s) => String(s.id).toUpperCase() === String(state.activeSourceId || "").toUpperCase(),
    );
    if (src?.evidence_text) copyText(src.evidence_text, `${src.display_id || src.id} excerpt`);
  });

  elements.toggleMatrixButton.addEventListener("click", () => {
    const hidden = elements.coverageMatrixWrap.hidden;
    elements.coverageMatrixWrap.hidden = !hidden;
    elements.toggleMatrixButton.setAttribute("aria-expanded", String(hidden));
    elements.toggleMatrixButton.textContent = hidden ? "Hide matrix" : "Coverage matrix";
  });

  for (const button of elements.docSegButtons) {
    button.addEventListener("click", () => {
      if (button.disabled) return;
      elements.documentFilter.value = button.dataset.docSeg;
      syncDocSeg();
      elements.documentFilter.dispatchEvent(new Event("change", { bubbles: true }));
    });
  }

  elements.companyPickerButton.addEventListener("click", () => {
    if (elements.companyMenu.hidden) openCompanyMenu();
    else closeCompanyMenu();
  });
  elements.companyPickerButton.addEventListener("keydown", (event) => {
    if (["ArrowDown", "ArrowUp"].includes(event.key)) {
      event.preventDefault();
      openCompanyMenu({ focusSelected: true });
    }
    if (event.key === "Escape") closeCompanyMenu();
  });
  elements.companyMenu.addEventListener("keydown", (event) => {
    const options = [...elements.companyMenu.querySelectorAll(".company-option")];
    const currentIndex = options.indexOf(document.activeElement);
    if (["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
      event.preventDefault();
      let nextIndex = currentIndex;
      if (event.key === "Home") nextIndex = 0;
      if (event.key === "End") nextIndex = options.length - 1;
      if (event.key === "ArrowDown") nextIndex = Math.min(currentIndex + 1, options.length - 1);
      if (event.key === "ArrowUp") nextIndex = Math.max(currentIndex - 1, 0);
      options[nextIndex]?.focus();
    }
    if (event.key === "Escape" || event.key === "Tab") {
      closeCompanyMenu({ restoreFocus: event.key === "Escape" });
    }
  });

  elements.stopButton.addEventListener("click", abortRequest);
  elements.retryButton.addEventListener("click", retryLastRequest);
  elements.closeTraceButton.addEventListener("click", () => elements.traceDialog.close());
  for (const dialog of [elements.traceDialog, elements.paletteDialog]) {
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close();
    });
  }

  elements.paletteInput.addEventListener("input", () => {
    state.paletteIndex = 0;
    renderPalette();
  });
  elements.paletteInput.addEventListener("keydown", (event) => {
    if (!state.paletteCommands.length) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      state.paletteIndex = (state.paletteIndex + 1) % state.paletteCommands.length;
      renderPalette();
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      state.paletteIndex = (state.paletteIndex - 1 + state.paletteCommands.length) % state.paletteCommands.length;
      renderPalette();
    } else if (event.key === "Enter") {
      event.preventDefault();
      const chosen = state.paletteCommands[state.paletteIndex];
      elements.paletteDialog.close();
      chosen?.run();
    }
  });

  for (const select of [elements.indexFilter, elements.companyFilter, elements.yearFilter, elements.documentFilter]) {
    select.addEventListener("change", handleFilterChange);
  }

  elements.questionInput.addEventListener("input", autoResizeInput);
  elements.questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      elements.composerForm.requestSubmit();
    }
  });
  elements.composerForm.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion(elements.questionInput.value);
  });

  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (elements.paletteDialog.open) elements.paletteDialog.close();
      else openPalette();
      return;
    }
    if (event.key === "Escape") {
      if (elements.paletteDialog.open) return;
      if (elements.traceDialog.open) return;
      closeMobileSidebar();
      closeCompanyMenu();
      closeThemeMenu();
      closeHistoryMenus();
      if (state.drawerOpen) closeEvidenceDrawer();
      return;
    }
    const tag = document.activeElement?.tagName;
    if (
      event.key === "/"
      && !elements.paletteDialog.open
      && !elements.traceDialog.open
      && !["INPUT", "TEXTAREA", "SELECT"].includes(tag)
    ) {
      event.preventDefault();
      elements.questionInput.focus();
    }
  });

  document.addEventListener("pointerdown", (event) => {
    if (!elements.companyPicker.contains(event.target)) closeCompanyMenu();
    if (!elements.themePicker.contains(event.target)) closeThemeMenu();
    if (!elements.historyList.contains(event.target)) closeHistoryMenus();
  });

  window.addEventListener("resize", () => requestAnimationFrame(moveSegThumb));
  if (typeof ResizeObserver === "function") {
    new ResizeObserver(() => requestAnimationFrame(moveSegThumb)).observe(elements.appShell);
  }

  setupDrawerResize();
}

function initialize() {
  applyTheme(state.theme);
  setSidebarCollapsed(state.sidebarCollapsed, { persist: false });
  loadHistory();
  bindEvents();
  renderHistory();
  renderConversation();
  autoResizeInput();
  loadServerState();
}

initialize();
