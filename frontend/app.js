/**
 * Pakistan Constitution RAG — Frontend Application
 *
 * Handles:
 *  - API communication (health, stats, retrieve, ask)
 *  - Mode switching (Full Answer / Retrieve Only)
 *  - Dynamic result card rendering with score bars
 *  - Answer panel with citation extraction
 *  - Diagnostics panel
 *  - Dark/light theme toggle
 *  - Keyboard shortcuts (Ctrl+Enter to submit)
 */

'use strict';

/* ══════════════════════════════════════════════════════════════════════════
   Configuration
   ══════════════════════════════════════════════════════════════════════════ */

const API_BASE = '';   // Same origin — FastAPI serves the frontend

/* ══════════════════════════════════════════════════════════════════════════
   DOM references
   ══════════════════════════════════════════════════════════════════════════ */

const $ = (id) => document.getElementById(id);

const DOM = {
  // Navbar
  healthDot: $('healthDot'),
  healthLabel: $('healthLabel'),
  themeToggle: $('themeToggle'),
  themeIconDark: $('themeIconDark'),
  themeIconLight: $('themeIconLight'),

  // Hero stats
  statDocs: $('statDocs'),
  statModel: $('statModel'),
  statEmbedding: $('statEmbedding'),

  // Query
  modeAsk: $('modeAsk'),
  modeRetrieve: $('modeRetrieve'),
  queryInput: $('queryInput'),
  submitBtn: $('submitBtn'),
  topKSlider: $('topKSlider'),
  topKValue: $('topKValue'),

  // Results
  resultsSection: $('resultsSection'),
  errorBanner: $('errorBanner'),
  errorMessage: $('errorMessage'),

  answerPanel: $('answerPanel'),
  answerMeta: $('answerMeta'),
  answerBody: $('answerBody'),
  answerFooter: $('answerFooter'),

  resultsHeader: $('resultsHeader'),
  resultsCount: $('resultsCount'),
  collapseChunks: $('collapseChunks'),
  chunksGrid: $('chunksGrid'),

  diagnosticsPanel: $('diagnosticsPanel'),
  diagnosticsToggle: $('diagnosticsToggle'),
  diagnosticsBody: $('diagnosticsBody'),
  diagBadge: $('diagBadge'),
  diagGrid: $('diagGrid'),

  // Example chips
  exampleChips: document.querySelectorAll('.example-chip'),
};

/* ══════════════════════════════════════════════════════════════════════════
   State
   ══════════════════════════════════════════════════════════════════════════ */

const state = {
  mode: 'ask',      // 'ask' | 'retrieve'
  loading: false,
  lastResults: [],
};

/* ══════════════════════════════════════════════════════════════════════════
   Theme
   ══════════════════════════════════════════════════════════════════════════ */

function initTheme() {
  const saved = localStorage.getItem('rag-theme') || 'dark';
  applyTheme(saved);
}

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('rag-theme', theme);
  const isDark = theme === 'dark';
  DOM.themeIconDark.style.display = isDark ? 'block' : 'none';
  DOM.themeIconLight.style.display = isDark ? 'none' : 'block';
}

DOM.themeToggle.addEventListener('click', () => {
  const current = document.documentElement.getAttribute('data-theme') || 'dark';
  applyTheme(current === 'dark' ? 'light' : 'dark');
});

/* ══════════════════════════════════════════════════════════════════════════
   Health & Stats
   ══════════════════════════════════════════════════════════════════════════ */

async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (data.status === 'ready') {
      DOM.healthDot.className = 'health-dot ready';
      DOM.healthLabel.textContent = 'API Ready';

      // Update hero stats
      DOM.statDocs.textContent = (data.documents || 0).toLocaleString();
      DOM.statModel.textContent = shortModelName(data.llm_model || '—');
      DOM.statEmbedding.textContent = shortModelName(data.embedding_model || '—');
    } else {
      DOM.healthDot.className = 'health-dot loading';
      DOM.healthLabel.textContent = 'Initializing...';
      setTimeout(checkHealth, 3000);
    }
  } catch {
    DOM.healthDot.className = 'health-dot error';
    DOM.healthLabel.textContent = 'API Offline';
    setTimeout(checkHealth, 8000);
  }
}

function shortModelName(name) {
  // "mistralai/mistral-7b-instruct" → "Mistral-7B"
  if (!name || name === '—') return '—';
  const parts = name.split('/');
  const last = parts[parts.length - 1];
  return last.replace(/-instruct$/i, '')
    .split('-')
    .map(p => p.charAt(0).toUpperCase() + p.slice(1))
    .join('-');
}

/* ══════════════════════════════════════════════════════════════════════════
   Mode Toggle
   ══════════════════════════════════════════════════════════════════════════ */

function setMode(mode) {
  state.mode = mode;
  const isAsk = mode === 'ask';
  DOM.modeAsk.classList.toggle('active', isAsk);
  DOM.modeAsk.setAttribute('aria-checked', String(isAsk));
  DOM.modeRetrieve.classList.toggle('active', !isAsk);
  DOM.modeRetrieve.setAttribute('aria-checked', String(!isAsk));
  DOM.submitBtn.querySelector('.submit-label').textContent = isAsk ? 'Ask' : 'Retrieve';
}

DOM.modeAsk.addEventListener('click', () => setMode('ask'));
DOM.modeRetrieve.addEventListener('click', () => setMode('retrieve'));

/* ══════════════════════════════════════════════════════════════════════════
   Top-K Slider
   ══════════════════════════════════════════════════════════════════════════ */

DOM.topKSlider.addEventListener('input', () => {
  const v = DOM.topKSlider.value;
  DOM.topKValue.textContent = v;
  DOM.topKSlider.setAttribute('aria-valuenow', v);
});

/* ══════════════════════════════════════════════════════════════════════════
   Example chips
   ══════════════════════════════════════════════════════════════════════════ */

DOM.exampleChips.forEach(chip => {
  chip.addEventListener('click', () => {
    DOM.queryInput.value = chip.dataset.q;
    DOM.queryInput.focus();
    autoResizeTextarea();
  });
});

/* ══════════════════════════════════════════════════════════════════════════
   Auto-resize textarea
   ══════════════════════════════════════════════════════════════════════════ */

function autoResizeTextarea() {
  const ta = DOM.queryInput;
  ta.style.height = 'auto';
  ta.style.height = Math.min(ta.scrollHeight, 200) + 'px';
}

DOM.queryInput.addEventListener('input', autoResizeTextarea);

/* ══════════════════════════════════════════════════════════════════════════
   Submit (keyboard + button)
   ══════════════════════════════════════════════════════════════════════════ */

DOM.submitBtn.addEventListener('click', handleSubmit);

DOM.queryInput.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    handleSubmit();
  }
});

async function handleSubmit() {
  if (state.loading) return;

  const query = DOM.queryInput.value.trim();
  if (!query) {
    DOM.queryInput.focus();
    return;
  }

  const topK = parseInt(DOM.topKSlider.value, 10);

  if (state.mode === 'ask') {
    await runAsk(query, topK);
  } else {
    await runRetrieve(query, topK);
  }
}

/* ══════════════════════════════════════════════════════════════════════════
   API calls
   ══════════════════════════════════════════════════════════════════════════ */

async function runAsk(question, topK) {
  setLoading(true, 'Retrieving context and generating answer...');
  hideError();
  clearResults();

  try {
    const res = await fetch(`${API_BASE}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, top_k: topK, return_context: false }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error ${res.status}`);
    }

    const data = await res.json();
    state.lastResults = data.results || [];

    renderAnswerPanel(data);
    renderChunks(data.results || []);
    renderDiagnostics(data);

  } catch (err) {
    showError(err.message || 'Failed to get answer. Is the API running?');
  } finally {
    setLoading(false);
  }
}

async function runRetrieve(question, topK) {
  setLoading(true, 'Searching constitutional database...');
  hideError();
  clearResults();

  try {
    const res = await fetch(`${API_BASE}/retrieve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, top_k: topK }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error ${res.status}`);
    }

    const data = await res.json();
    state.lastResults = data.results || [];

    // No answer panel in retrieve-only mode
    renderChunks(data.results || []);
    renderDiagnosticsRetrieve(data);

  } catch (err) {
    showError(err.message || 'Failed to retrieve. Is the API running?');
  } finally {
    setLoading(false);
  }
}

/* ══════════════════════════════════════════════════════════════════════════
   Rendering — Answer Panel
   ══════════════════════════════════════════════════════════════════════════ */

function renderAnswerPanel(data) {
  show(DOM.answerPanel);

  DOM.answerMeta.textContent =
    `${data.retrieved_count} chunks · ~${data.context_tokens_est} context tokens`;

  // Render answer text with article citation highlighting
  const highlighted = highlightCitations(escapeHtml(data.answer || ''));
  DOM.answerBody.innerHTML = highlighted;

  // Citation tags in footer
  const articles = extractArticleNumbers(data.answer || '');
  if (articles.length) {
    DOM.answerFooter.innerHTML = articles
      .map(a => `<span class="citation-tag">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:11px;height:11px"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
        Article ${a}
      </span>`)
      .join('');
  } else {
    DOM.answerFooter.innerHTML = '';
  }
}

function highlightCitations(text) {
  // Bold "Article N" references
  return text.replace(
    /\b(Article\s+\d+[A-Za-z]?)\b/gi,
    '<strong>$1</strong>'
  );
}

function extractArticleNumbers(text) {
  const matches = [...text.matchAll(/\bArticle\s+(\d+[A-Za-z]?)\b/gi)];
  const seen = new Set();
  const out = [];
  for (const m of matches) {
    const num = m[1].toUpperCase();
    if (!seen.has(num)) { seen.add(num); out.push(num); }
  }
  return out;
}

/* ══════════════════════════════════════════════════════════════════════════
   Rendering — Chunk Cards
   ══════════════════════════════════════════════════════════════════════════ */

function renderChunks(results) {
  if (!results.length) return;

  show(DOM.resultsHeader);
  DOM.resultsCount.textContent = results.length;
  DOM.chunksGrid.innerHTML = '';

  results.forEach((r, i) => {
    const card = buildChunkCard(r, i + 1);
    DOM.chunksGrid.appendChild(card);
  });

  // Collapse button
  DOM.collapseChunks.setAttribute('aria-expanded', 'true');
  DOM.collapseChunks.onclick = () => {
    const expanded = DOM.collapseChunks.getAttribute('aria-expanded') === 'true';
    DOM.collapseChunks.setAttribute('aria-expanded', String(!expanded));
    DOM.chunksGrid.style.display = expanded ? 'none' : 'grid';
  };
}

function buildChunkCard(r, rank) {
  const card = document.createElement('article');
  card.className = 'chunk-card';
  card.setAttribute('role', 'listitem');
  card.setAttribute('aria-label', `Result ${rank}: Article ${r.article_number}`);

  const articleNum = r.article_number || '?';
  const articleTitle = r.article_title || 'Unknown';
  const pageStart = r.page_start || '?';
  const pageEnd = r.page_end || '?';
  const pageLabel = pageStart === pageEnd ? `p.${pageStart}` : `pp.${pageStart}–${pageEnd}`;
  const previewText = escapeHtml((r.text_preview || '').substring(0, 400));
  const fullText = escapeHtml(r.text_preview || '');

  const finalPct = Math.round(r.final_score * 100);
  const semPct = Math.round(r.semantic_sim * 100);
  const kwPct = Math.round(r.keyword_score * 100);
  const boostPct = Math.round(r.article_boost * 100);

  card.innerHTML = `
    <div class="chunk-card-header">
      <div class="article-badge" aria-label="Article ${articleNum}">
        <span class="badge-art">ART.</span>
        <span class="badge-num">${escapeHtml(articleNum)}</span>
      </div>
      <div class="chunk-meta">
        <p class="chunk-title">${escapeHtml(articleTitle)}</p>
        <div class="chunk-info">
          <span class="info-tag">${pageLabel}</span>
          ${r.sentence_count ? `<span class="info-tag">${r.sentence_count} sentences</span>` : ''}
          ${r.chunk_id ? `<span class="info-tag">Chunk #${r.chunk_id}</span>` : ''}
        </div>
      </div>
    </div>

    <div class="score-bars" aria-label="Relevance scores">
      <div class="score-row">
        <span class="score-label">Final score</span>
        <div class="score-bar-track"><div class="score-bar-fill bar-final" style="width:0%" data-target="${finalPct}%"></div></div>
        <span class="score-val">${r.final_score.toFixed(3)}</span>
      </div>
      <div class="score-row">
        <span class="score-label">Semantic sim</span>
        <div class="score-bar-track"><div class="score-bar-fill bar-semantic" style="width:0%" data-target="${semPct}%"></div></div>
        <span class="score-val">${r.semantic_sim.toFixed(3)}</span>
      </div>
      <div class="score-row">
        <span class="score-label">Keyword overlap</span>
        <div class="score-bar-track"><div class="score-bar-fill bar-keyword" style="width:0%" data-target="${kwPct}%"></div></div>
        <span class="score-val">${r.keyword_score.toFixed(3)}</span>
      </div>
      <div class="score-row">
        <span class="score-label">Article boost</span>
        <div class="score-bar-track"><div class="score-bar-fill bar-boost" style="width:0%" data-target="${boostPct}%"></div></div>
        <span class="score-val">${r.article_boost.toFixed(3)}</span>
      </div>
    </div>

    <div class="chunk-text-preview" aria-label="Text preview">${previewText}${previewText.length >= 400 ? '…' : ''}</div>
    <div class="chunk-text-full"   aria-label="Full text">${fullText}</div>

    <div class="chunk-card-footer">
      <span class="final-score" aria-label="Final relevance score">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:13px;height:13px" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>
        ${r.final_score.toFixed(4)}
      </span>
      <button class="expand-btn" aria-label="Expand full text">Expand ↓</button>
    </div>
  `;

  // Expand / collapse text
  const expandBtn = card.querySelector('.expand-btn');
  expandBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const isExpanded = card.classList.toggle('expanded');
    expandBtn.textContent = isExpanded ? 'Collapse ↑' : 'Expand ↓';
  });

  // Animate score bars after insertion
  requestAnimationFrame(() => {
    setTimeout(() => {
      card.querySelectorAll('.score-bar-fill').forEach(bar => {
        bar.style.width = bar.dataset.target;
      });
    }, 100);
  });

  return card;
}

/* ══════════════════════════════════════════════════════════════════════════
   Rendering — Diagnostics
   ══════════════════════════════════════════════════════════════════════════ */

function renderDiagnostics(data) {
  const items = [
    { label: 'Query Mode', value: 'Full RAG Answer' },
    { label: 'Chunks Retrieved', value: data.retrieved_count },
    { label: 'Context Tokens Est.', value: `~${data.context_tokens_est}` },
    { label: 'Top Article', value: data.results[0] ? `Art. ${data.results[0].article_number}` : '—' },
    { label: 'Top Score', value: data.results[0] ? data.results[0].final_score.toFixed(4) : '—' },
    { label: 'Chunks in UI', value: data.results.length },
  ];
  renderDiagGrid(items, `${data.retrieved_count} chunks · ~${data.context_tokens_est} tok`);
}

function renderDiagnosticsRetrieve(data) {
  const items = [
    { label: 'Query Mode', value: 'Retrieve Only' },
    { label: 'Chunks Retrieved', value: data.retrieved_count },
    { label: 'Top Article', value: data.results[0] ? `Art. ${data.results[0].article_number}` : '—' },
    { label: 'Top Score', value: data.results[0] ? data.results[0].final_score.toFixed(4) : '—' },
    { label: 'Chunks in UI', value: data.results.length },
  ];
  renderDiagGrid(items, `${data.retrieved_count} chunks`);
}

function renderDiagGrid(items, badgeText) {
  show(DOM.diagnosticsPanel);
  DOM.diagBadge.textContent = badgeText;
  DOM.diagGrid.innerHTML = items.map(item => `
    <div class="diag-item">
      <div class="diag-item-label">${escapeHtml(item.label)}</div>
      <div class="diag-item-value">${escapeHtml(String(item.value))}</div>
    </div>
  `).join('');

  // Diagnostics toggle
  DOM.diagnosticsToggle.onclick = () => {
    const expanded = DOM.diagnosticsToggle.getAttribute('aria-expanded') === 'true';
    DOM.diagnosticsToggle.setAttribute('aria-expanded', String(!expanded));
    if (expanded) {
      hide(DOM.diagnosticsBody);
    } else {
      show(DOM.diagnosticsBody);
    }
  };
}

/* ══════════════════════════════════════════════════════════════════════════
   UI Helpers
   ══════════════════════════════════════════════════════════════════════════ */

function setLoading(loading) {
  state.loading = loading;
  DOM.submitBtn.disabled = loading;
}

function showError(msg) {
  DOM.errorMessage.textContent = msg;
  show(DOM.errorBanner);
}

function hideError() {
  hide(DOM.errorBanner);
}

function clearResults() {
  hide(DOM.answerPanel);
  hide(DOM.resultsHeader);
  hide(DOM.diagnosticsPanel);
  DOM.chunksGrid.innerHTML = '';
  DOM.diagGrid.innerHTML = '';
  DOM.answerBody.innerHTML = '';
  DOM.answerFooter.innerHTML = '';
}

function show(el) {
  if (!el) return;
  el.hidden = false;
  el.removeAttribute('hidden');
}

function hide(el) {
  if (!el) return;
  el.hidden = true;
}

function escapeHtml(text) {
  const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
  return String(text).replace(/[&<>"']/g, m => map[m]);
}

/* ══════════════════════════════════════════════════════════════════════════
   Init
   ══════════════════════════════════════════════════════════════════════════ */

function init() {
  initTheme();
  checkHealth();

  // Collapse chunks by default on mobile
  if (window.innerWidth < 768) {
    DOM.collapseChunks?.setAttribute('aria-expanded', 'false');
  }

  console.log('%c🏛 Pakistan Constitution RAG', 'color:#00c678;font-size:16px;font-weight:700');
  console.log('%cHybrid RAG · Structure-Aware · Article-Grounded', 'color:#4d7060');
}

document.addEventListener('DOMContentLoaded', init);
