/* FinReport RAG 单列交互流脚本：自动识企 + 吸顶输入 + 分步动效 + 去重引用悬停/定位 + 表格行高亮 */

const PRESETS = [
  {
    label: "查比亚迪季度利润",
    company: "比亚迪",
    year: "2025",
    query: "比亚迪2025年第二季度和第四季度归属于上市公司股东的扣除非经常性损益的净利润分别是多少元？",
  },
  {
    label: "查汇川子公司业绩",
    company: "汇川技术",
    year: "2025",
    query: "汇川技术控股子公司“联合动力”2025年实现营业收入和净利润分别是多少元？其募集资金对汇川技术合并层面货币资金和筹资活动现金流产生了什么影响？",
  },
  {
    label: "查迈瑞销量变化",
    company: "迈瑞医疗",
    year: "2025",
    query: "迈瑞医疗2025年监护仪产品销售量和生产量同比减少超过30%的主要原因是什么？",
  },
  {
    label: "试试年报里没有的信息",
    company: "迈瑞医疗",
    year: "2025",
    query: "迈瑞医疗2025年第一大客户（客户一）的具体公司全称是什么？",
  },
];

const ABLATION_BARS = [
  { label: "原页命中率（全量 34 题）", a: 67.7, d: 100.0 },
  { label: "纯 PDF 复杂表命中率（12 题）", a: 50.0, d: 100.0 },
  { label: "表格数值题回答正确率（14 题）", a: 35.7, d: 100.0 },
  { label: "跨章节综合题正确率（8 题）", a: 37.5, d: 87.5 },
  { label: "全量回答正确率（34 题）", a: 58.8, d: 94.1 },
  { label: "可答题误拒率（越低越好）", a: 32.4, d: 2.9 },
];

const HERO_WORDS = ["原页页码出处", "完整财务附表", "无依据绝不瞎编"];
const VALID_VIEWS = new Set(["home", "workbench", "eval"]);
const DEFAULT_COMPANIES = ["比亚迪", "汇川技术", "迈瑞医疗"];
const COMPANY_KEYWORDS = [
  ["比亚迪", "比亚迪"],
  ["汇川", "汇川技术"],
  ["迈瑞", "迈瑞医疗"],
];

const state = {
  view: "home",
  company: "比亚迪",
  year: "2025",
  mode: "config_d",
  debug: new URLSearchParams(location.search).get("debug") === "1",
  traceMode: "",
  docs: [],
  companies: [...DEFAULT_COMPANIES],
  evidences: [],
  citations: [],
  busy: false,
  progressTimers: [],
};

const $ = (id) => document.getElementById(id);
const prefersReducedMotion = () => (
  window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
);

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[ch]
  ));
}

function formatBeijingTime(isoStr) {
  const ms = Date.parse(isoStr || "");
  if (Number.isNaN(ms)) return String(isoStr || "-");
  const bj = new Date(ms + 8 * 3600 * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return (
    `${bj.getUTCFullYear()}-${pad(bj.getUTCMonth() + 1)}-${pad(bj.getUTCDate())} ` +
    `${pad(bj.getUTCHours())}:${pad(bj.getUTCMinutes())}:${pad(bj.getUTCSeconds())}`
  );
}

/* ---------------- 视图路由 ---------------- */
function switchView(viewName, updateHash = true) {
  const target = VALID_VIEWS.has(viewName) ? viewName : "home";
  state.view = target;
  VALID_VIEWS.forEach((v) => {
    const sec = $(`view-${v}`);
    if (sec) sec.hidden = v !== target;
  });
  document.querySelectorAll(".nav-pill[data-nav]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.nav === target);
  });
  if (updateHash && location.hash !== `#${target}`) {
    history.replaceState(null, "", `#${target}`);
  }
  hidePopover();
  if (target === "eval") {
    loadTraces();
    observeBars();
  }
}

function initRouter() {
  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.nav));
  });
  document.querySelectorAll("[data-go]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.go));
  });
  window.addEventListener("hashchange", () => {
    const h = location.hash.replace("#", "").trim();
    switchView(VALID_VIEWS.has(h) ? h : "home", false);
  });
  const initial = location.hash.replace("#", "").trim();
  switchView(VALID_VIEWS.has(initial) ? initial : "home", false);
}

function initHeroWord() {
  let idx = 0;
  const wordEl = $("heroWord");
  if (!wordEl || prefersReducedMotion()) return;
  setInterval(() => {
    idx = (idx + 1) % HERO_WORDS.length;
    wordEl.style.opacity = "0";
    setTimeout(() => {
      wordEl.textContent = HERO_WORDS[idx];
      wordEl.style.opacity = "1";
    }, 200);
  }, 3000);
}

/* ---------------- 公司选择与问题自动识别 ---------------- */
function renderCompanyPills() {
  const box = $("companyPills");
  if (!box) return;
  box.innerHTML = state.companies.map((c) =>
    `<button type="button" class="filter-pill${state.company === c ? " active" : ""}" data-company="${esc(c)}">${esc(c)}</button>`
  ).join("");
  box.querySelectorAll(".filter-pill").forEach((el) => {
    el.addEventListener("click", () => {
      state.company = el.dataset.company || state.companies[0];
      renderCompanyPills();
    });
  });
}

function autoDetectCompany(text, showHint = true) {
  const s = String(text || "");
  for (const [kw, target] of COMPANY_KEYWORDS) {
    if (s.includes(kw) && state.companies.includes(target)) {
      if (state.company !== target) {
        state.company = target;
        renderCompanyPills();
        if (showHint) {
          const hint = $("autoDetectHint");
          hint.textContent = `已自动识别为 ${target}`;
          hint.hidden = false;
          clearTimeout(hint._timer);
          hint._timer = setTimeout(() => { hint.hidden = true; }, 2200);
        }
      }
      return;
    }
  }
}

function renderCorpusStrip() {
  const strip = $("corpusStrip");
  if (!strip || !state.companies.length) return;
  const byCompany = new Map();
  state.docs.forEach((d) => {
    if (!byCompany.has(d.company)) byCompany.set(d.company, []);
    byCompany.get(d.company).push(d);
  });
  strip.innerHTML = state.companies.map((c) => {
    const items = byCompany.get(c) || [];
    const ar = items.find((x) => x.doc_type === "annual_report");
    const pages = ar ? `${ar.page_count} 页` : "年报";
    return `<button type="button" class="glass-card corpus-card" data-jump-company="${esc(c)}">
      <div class="corpus-card-head">
        <span class="corpus-title">${esc(c)}</span>
        <span class="corpus-go">去提问 →</span>
      </div>
      <div class="corpus-meta">2025 年度报告 · ${esc(pages)}</div>
    </button>`;
  }).join("");
  strip.querySelectorAll("[data-jump-company]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.company = btn.dataset.jumpCompany || state.companies[0];
      renderCompanyPills();
      switchView("workbench");
      $("queryInput").focus();
    });
  });
}

function renderPresets() {
  const bar = $("presetBar");
  if (!bar) return;
  const chips = PRESETS.map((p, idx) =>
    `<button type="button" class="preset-chip" data-preset="${idx}">${esc(p.label)}</button>`
  ).join("");
  bar.innerHTML = `<span class="preset-label">试试这样问：</span>${chips}`;
  bar.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[Number(btn.dataset.preset)];
      if (!p) return;
      state.company = p.company;
      state.year = p.year;
      renderCompanyPills();
      const input = $("queryInput");
      input.value = p.query;
      $("charCount").textContent = `${input.value.length} / 500 · Ctrl+Enter 发送`;
      input.focus();
    });
  });
}

async function loadMeta() {
  try {
    const [hr, dr] = await Promise.all([fetch("/health"), fetch("/api/documents")]);
    if (dr.ok) {
      const d = await dr.json();
      state.docs = d.documents || [];
      if (d.companies && d.companies.length) {
        state.companies = d.companies;
        if (!state.companies.includes(state.company)) state.company = state.companies[0];
      }
      if (d.fiscal_years && d.fiscal_years.length) {
        state.year = String(d.fiscal_years[0]);
      }
      renderCompanyPills();
      renderCorpusStrip();
    }
    if (hr.ok) {
      const h = await hr.json();
      const pill = $("healthPill");
      pill.className = h.status === "ok" ? "health-pill" : "health-pill warn";
      $("healthText").textContent = h.status === "ok" ? `${state.companies.length} 家 2025 年报已就绪` : "服务降级（待配置在线密钥）";
    }
  } catch (_) {
    $("healthPill").className = "health-pill warn";
    $("healthText").textContent = "服务连接异常";
  }
}

/* ---------------- XSS 安全渲染：亿元转换 + 引用胶囊 + 表格行高亮 ---------------- */
function extractHitNumbers(answer) {
  const hits = new Set();
  const matches = String(answer || "").match(/\d[\d,]*(?:\.\d+)?/g) || [];
  for (const m of matches) {
    const plain = m.replace(/,/g, "");
    if (plain.length >= 3) {
      hits.add(plain);
      hits.add(plain.replace(/\.00$/, ""));
    }
  }
  return Array.from(hits);
}

function formatReadableYuan(escapedSegment) {
  // 对 >= 1 亿元的精确元金额（至少 9 位整数）补充约合亿元提示，保留原文精确数字
  return escapedSegment.replace(/(\d{1,3}(?:,\d{3}){2,}|\d{9,})(\.\d+)?\s*元/g, (full, intPart, decPart) => {
    const num = Number(intPart.replace(/,/g, "") + (decPart || ""));
    if (!Number.isFinite(num) || num < 1e8) return full;
    const yi = (num / 1e8).toFixed(2);
    return `${full}<span class="num-human">（约 ${yi} 亿元）</span>`;
  });
}

function renderAnswerHtml(rawAnswer, citations) {
  const escaped = esc(rawAnswer || "");
  const citeMap = new Map();
  (citations || []).forEach((c) => citeMap.set(`${c.company}#${c.page_no}`, c.valid));
  const citeRe = /\[([^\[\]\n]{1,30}?)\s+P\.(\d+)(?:\s*[-–~]\s*P?\.?(\d+))?\]/g;

  const lines = escaped.split(/\r?\n/);
  return lines.map((line, li) => {
    let out = "";
    let last = 0;
    citeRe.lastIndex = 0;
    let m;
    while ((m = citeRe.exec(line)) !== null) {
      out += formatReadableYuan(line.slice(last, m.index));
      const [full, comp, p1, p2] = m;
      const key = `${comp}#${p1}`;
      const valid = citeMap.has(key) ? citeMap.get(key) : true;
      const endPage = p2 || p1;
      out += `<button type="button" class="cite-pill${valid ? "" : " invalid"}" data-cite-company="${comp}" data-cite-start="${p1}" data-cite-end="${endPage}" data-valid="${valid ? "1" : "0"}">${full}${valid ? " ✓" : " ⚠"}</button>`;
      last = citeRe.lastIndex;
    }
    out += formatReadableYuan(line.slice(last));
    const delay = Math.min(li * 60, 260);
    return `<div class="ans-seg" style="animation-delay:${delay}ms">${out || "&nbsp;"}</div>`;
  }).join("");
}

function isNumericCell(text) {
  return /^[-+]?[\d,]+(?:\.\d+)?%?$/.test(text) || text === "-" || text === "—";
}

function splitTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((c) => c.trim());
}

function isSepRow(line) {
  return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
}

function cellMatchesHit(rawCell, hitNums) {
  if (!hitNums.length) return false;
  const plain = rawCell.replace(/,/g, "").replace(/\.00\b/, "");
  return hitNums.some((n) => n.length >= 4 && plain.includes(n));
}

function renderSnippetHtml(rawText, hitNums) {
  const lines = String(rawText || "").split(/\r?\n/);
  const parts = [];
  let proseBuf = [];

  const flushProse = () => {
    if (!proseBuf.length) return;
    parts.push(`<div class="prose-block">${proseBuf.map((l) => esc(l)).join("\n")}</div>`);
    proseBuf = [];
  };

  let i = 0;
  while (i < lines.length) {
    if (i + 1 < lines.length && lines[i].includes("|") && isSepRow(lines[i + 1])) {
      flushProse();
      const headers = splitTableRow(lines[i]);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const numCols = headers.map((_, ci) =>
        rows.length > 0 && rows.every((r) => isNumericCell((r[ci] || "").trim()))
      );
      const thHtml = headers.map((h, ci) => `<th class="${numCols[ci] ? "num" : ""}">${esc(h)}</th>`).join("");
      const tbHtml = rows.map((r) => {
        const cellHits = headers.map((_, ci) => cellMatchesHit(r[ci] ?? "", hitNums));
        const rowHit = cellHits.some(Boolean);
        const tds = headers.map((_, ci) => {
          const cell = r[ci] ?? "";
          const cls = [
            numCols[ci] || isNumericCell(cell) ? "num" : "",
            cellHits[ci] ? "cell-hit" : "",
          ].filter(Boolean).join(" ");
          return `<td class="${cls}">${esc(cell)}</td>`;
        }).join("");
        return `<tr class="${rowHit ? "row-hit" : ""}">${tds}</tr>`;
      }).join("");
      parts.push(`<div class="table-wrap"><table class="fin-table"><thead><tr>${thHtml}</tr></thead><tbody>${tbHtml}</tbody></table></div>`);
      continue;
    }
    proseBuf.push(lines[i]);
    i += 1;
  }
  flushProse();
  return parts.join("") || '<div class="prose-block">（空内容）</div>';
}

/* ---------------- 证据卡片分组与引用联动 ---------------- */
function collectAnswerCiteRanges(rawAnswer) {
  const ranges = [];
  const re = /\[([^\[\]\n]{1,30}?)\s+P\.(\d+)(?:\s*[-–~]\s*P?\.?(\d+))?\]/g;
  let m;
  while ((m = re.exec(rawAnswer || "")) !== null) {
    const start = Number(m[2]);
    const end = Number(m[3] || m[2]);
    ranges.push({ company: m[1], start, end });
  }
  return ranges;
}

function isEvidenceCited(ev, ranges) {
  return ranges.some((r) => (
    ev.company === r.company && ev.page_no <= r.end && ev.page_end >= r.start
  ));
}

function renderEvidenceCard(ev, cited, openByDefault, hitNums) {
  const pages = ev.page_end > ev.page_no ? `P.${ev.page_no}-${ev.page_end}` : `P.${ev.page_no}`;
  const isTbl = ev.content_type === "table";
  const relText = ev.score_type === "rerank"
    ? (ev.score >= 0.85 ? "高度相关" : (ev.score >= 0.5 ? "相关" : "参考"))
    : "参考";
  const debugScore = state.debug ? ` (${Number(ev.score).toFixed(4)})` : "";

  return `<details class="ev-card reveal${cited ? " cited" : ""}" data-company="${esc(ev.company)}" data-page-no="${ev.page_no}" data-page-end="${ev.page_end}"${openByDefault ? " open" : ""}>
    <summary>
      <div class="ev-left">
        <strong>${esc(ev.company)} · ${pages}</strong>
        <span style="color:var(--text-2);">${esc(ev.section || ev.doc_id)}</span>
      </div>
      <div class="ev-right">
        <span class="ev-kind ${isTbl ? "table" : "text"}">${isTbl ? "财务表格" : "正文"}</span>
        <span class="rel-badge${cited ? "" : " mid"}">${cited ? "本答案引用" : relText}${esc(debugScore)}</span>
      </div>
    </summary>
    <div class="ev-body">${renderSnippetHtml(ev.snippet, hitNums)}</div>
  </details>`;
}

function jumpToEvidence(company, startPage, endPage) {
  const cards = Array.from(document.querySelectorAll("#evidenceList .ev-card"));
  if (!cards.length) return;
  let target = cards.find((el) => (
    el.dataset.company === company
    && Number(el.dataset.pageNo) <= endPage
    && Number(el.dataset.pageEnd) >= startPage
  ));
  if (!target) {
    target = cards.find((el) => Number(el.dataset.pageNo) <= endPage && Number(el.dataset.pageEnd) >= startPage);
  }
  if (!target) return;

  const outerGroup = target.closest(".other-ev-group");
  if (outerGroup) outerGroup.open = true;
  target.open = true;
  target.classList.add("in-view");
  target.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "center" });
  target.classList.remove("flash-highlight");
  void target.offsetWidth;
  target.classList.add("flash-highlight");
}

function showPopoverForPill(pill) {
  const pop = $("citePopover");
  if (!pop) return;
  const comp = pill.dataset.citeCompany || "";
  const pStart = Number(pill.dataset.citeStart || 0);
  const pEnd = Number(pill.dataset.citeEnd || pStart);
  const valid = pill.dataset.valid === "1";

  const ev = state.evidences.find((e) => e.company === comp && e.page_no <= pEnd && e.page_end >= pStart)
    || state.evidences.find((e) => e.page_no <= pEnd && e.page_end >= pStart);
  if (!ev) return;

  const cleanText = ev.snippet.replace(/\|/g, " ").replace(/\s+/g, " ").trim();
  const excerpt = cleanText.slice(0, 150) + (cleanText.length > 150 ? "…" : "");
  const pageTxt = ev.page_end > ev.page_no ? `P.${ev.page_no}-${ev.page_end}` : `P.${ev.page_no}`;
  pop.innerHTML =
    `<div class="pop-head">${esc(ev.company)} · ${pageTxt} · ${esc(ev.section || ev.doc_id)}</div>` +
    `<div class="pop-snippet">${esc(excerpt)}</div>` +
    `<div class="pop-foot">${valid ? "✓ 页码已核验落在本次召回原页范围内 · 点击跳转下方原文" : "⚠ 该页码超出本次召回范围"}</div>`;
  pop.hidden = false;

  const rect = pill.getBoundingClientRect();
  const top = rect.bottom + 8 + pop.offsetHeight > window.innerHeight
    ? Math.max(8, rect.top - pop.offsetHeight - 8)
    : rect.bottom + 8;
  const left = Math.min(Math.max(12, rect.left), Math.max(12, window.innerWidth - pop.offsetWidth - 16));
  pop.style.top = `${top}px`;
  pop.style.left = `${left}px`;
}

function hidePopover() {
  const pop = $("citePopover");
  if (pop) pop.hidden = true;
}

/* ---------------- 滚动渐入与分步进度动画 ---------------- */
function observeReveals(container) {
  const items = Array.from((container || document).querySelectorAll(".reveal"));
  if (!items.length) return;
  if (prefersReducedMotion() || typeof IntersectionObserver === "undefined") {
    items.forEach((el) => el.classList.add("in-view"));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("in-view");
        io.unobserve(entry.target);
      }
    });
  }, { threshold: 0.08 });
  items.forEach((el) => io.observe(el));
}

function startProgressSteps() {
  stopProgressSteps();
  const card = $("progressCard");
  const ids = ["step-search", "step-rerank", "step-generate"];
  ids.forEach((id) => { $(id).className = "p-step"; });
  $("step-search").classList.add("active");
  card.hidden = false;
  if (prefersReducedMotion()) return;
  state.progressTimers.push(setTimeout(() => {
    $("step-search").className = "p-step done";
    $("step-rerank").classList.add("active");
  }, 450));
  state.progressTimers.push(setTimeout(() => {
    $("step-rerank").className = "p-step done";
    $("step-generate").classList.add("active");
  }, 1150));
}

function stopProgressSteps() {
  state.progressTimers.forEach(clearTimeout);
  state.progressTimers = [];
  $("progressCard").hidden = true;
}

/* ---------------- 问答渲染与提交 ---------------- */
function setCompactConsole(compact) {
  $("qaConsole").classList.toggle("compact", compact);
  $("clearSessionBtn").hidden = !compact;
}

function renderQAResult(query, data) {
  setCompactConsole(true);
  const card = $("answerCard");
  card.hidden = false;
  card.classList.remove("in-view");

  $("qBubble").textContent = query;
  const alerts = [];
  if (data.refused) {
    alerts.push('<div class="alert-banner refusal">未在年报中找到充分依据 · 系统已安全拒答，绝不编造数字。</div>');
  }
  if (data.rerank_degraded || data.vector_degraded) {
    alerts.push('<div class="alert-banner error">部分在线检索服务波动，本次已自动启用本地降级排序保障可用。</div>');
  }
  $("alertArea").innerHTML = alerts.join("");
  $("answerBody").innerHTML = renderAnswerHtml(data.answer, data.citations);

  const t = data.timings || {};
  const u = data.usage || {};
  $("traceToggle").hidden = false;
  $("traceToggle").open = false;
  $("traceDetail").textContent =
    `模式 ${data.mode} · 总耗时 ${t.total_ms ?? 0} ms（BM25 ${t.bm25_ms ?? 0} / Embed ${t.embed_ms ?? 0} / Vector ${t.vector_ms ?? 0} / Rerank ${t.rerank_ms ?? 0} / LLM ${t.llm_ms ?? 0}） · ` +
    `Tokens ${u.prompt_tokens ?? 0}/${u.completion_tokens ?? 0} · 估算 ¥${Number(u.estimated_cost_cny ?? 0).toFixed(5)}`;

  state.evidences = data.evidences || [];
  state.citations = data.citations || [];

  const evSec = $("evidenceSection");
  const evList = $("evidenceList");
  if (!state.evidences.length) {
    evSec.hidden = true;
    evList.innerHTML = "";
  } else {
    evSec.hidden = false;
    const ranges = collectAnswerCiteRanges(data.answer);
    const hitNums = extractHitNumbers(data.answer);
    const cited = state.evidences.filter((e) => isEvidenceCited(e, ranges));
    const others = state.evidences.filter((e) => !isEvidenceCited(e, ranges));

    const primaryList = cited.length ? cited : [state.evidences[0]];
    const secondaryList = cited.length ? others : state.evidences.slice(1);

    let html = primaryList.map((e) => renderEvidenceCard(e, true, true, hitNums)).join("");
    if (secondaryList.length) {
      html += `<details class="other-ev-group"><summary>查看其他 ${secondaryList.length} 条召回参考片段</summary><div class="other-ev-inner">`
        + secondaryList.map((e) => renderEvidenceCard(e, false, false, hitNums)).join("")
        + "</div></details>";
    }
    evList.innerHTML = html;
  }

  observeReveals($("view-workbench"));
  card.classList.add("in-view");
}

async function submitQA() {
  if (state.busy) return;
  const input = $("queryInput");
  const query = input.value.trim();
  if (!query) {
    $("answerCard").hidden = false;
    $("answerCard").classList.add("in-view");
    $("qBubble").textContent = "请先输入年报问题";
    $("alertArea").innerHTML = '<div class="alert-banner error">请输入问题内容后再提交。</div>';
    $("answerBody").textContent = "";
    $("traceToggle").hidden = true;
    $("evidenceSection").hidden = true;
    return;
  }

  autoDetectCompany(query, false);
  state.busy = true;
  const btn = $("askBtn");
  btn.disabled = true;
  btn.textContent = "检索中…";
  hidePopover();
  startProgressSteps();

  try {
    const resp = await fetch("/api/qa", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        company: state.company || null,
        fiscal_year: state.year ? Number(state.year) : null,
        mode: state.mode,
      }),
    });
    const data = await resp.json().catch(() => ({}));
    stopProgressSteps();
    if (!resp.ok) {
      setCompactConsole(true);
      $("answerCard").hidden = false;
      $("answerCard").classList.add("in-view");
      $("qBubble").textContent = query;
      $("alertArea").innerHTML = `<div class="alert-banner error">请求拦截或失败（HTTP ${resp.status}）：${esc(data.message || data.detail || "请稍后重试")}</div>`;
      $("answerBody").textContent = "";
      $("traceToggle").hidden = true;
      $("evidenceSection").hidden = true;
      return;
    }
    renderQAResult(query, data);
  } catch (_) {
    stopProgressSteps();
    setCompactConsole(true);
    $("answerCard").hidden = false;
    $("answerCard").classList.add("in-view");
    $("qBubble").textContent = query;
    $("alertArea").innerHTML = '<div class="alert-banner error">网络请求失败，请检查服务是否正常运行。</div>';
    $("traceToggle").hidden = true;
    $("evidenceSection").hidden = true;
  } finally {
    state.busy = false;
    btn.disabled = false;
    btn.textContent = "提问";
  }
}

/* ---------------- 评测页与条形图动效 ---------------- */
function renderAblationBars() {
  const box = $("ablationBars");
  if (!box) return;
  box.innerHTML = ABLATION_BARS.map((m) =>
    `<div class="bar-row">
      <div class="bar-head"><span>${esc(m.label)}</span><span style="font-family:var(--mono);color:#c7d2fe;">A ${m.a}% → D ${m.d}%</span></div>
      <div class="bar-pair">
        <div class="bar-line"><span style="width:18px;">A</span><div class="bar-track"><div class="bar-a" data-pct="${m.a}" style="width:0%;"></div></div><span>${m.a}%</span></div>
        <div class="bar-line"><span style="width:18px;color:#7dd3fc;">D</span><div class="bar-track"><div class="bar-d" data-pct="${m.d}" style="width:0%;"></div></div><span style="color:#e0e7ff;">${m.d}%</span></div>
      </div>
    </div>`
  ).join("");
}

function observeBars() {
  const bars = Array.from(document.querySelectorAll("#ablationBars [data-pct]"));
  if (!bars.length) return;
  const fillAll = () => bars.forEach((b) => { b.style.width = `${b.dataset.pct}%`; });
  if (prefersReducedMotion() || typeof IntersectionObserver === "undefined") {
    fillAll();
    return;
  }
  const box = $("ablationBars");
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) {
      fillAll();
      io.disconnect();
    }
  }, { threshold: 0.1 });
  io.observe(box);
}

async function loadTraces() {
  const body = $("tracesBody");
  if (!body) return;
  try {
    const qs = new URLSearchParams({ limit: "15", offset: "0" });
    if (state.traceMode) qs.set("mode", state.traceMode);
    const r = await fetch(`/api/traces?${qs.toString()}`);
    if (!r.ok) return;
    const d = await r.json();
    const s = d.summary;
    const tot = (s.stages && s.stages.total_ms) || { avg_ms: 0, p95_ms: 0 };
    $("trTotalCount").textContent = String(d.total);
    $("trLatency").textContent = `${tot.avg_ms} / ${tot.p95_ms} ms`;
    $("trAvgCost").textContent = `¥${Number(s.avg_cost_cny || 0).toFixed(5)}`;
    $("trBudget").textContent = `¥${s.today_cost_cny.toFixed(4)} / ¥${s.daily_budget_cny.toFixed(2)}`;
    const pct = s.daily_budget_cny > 0 ? Math.min(100, (s.today_cost_cny / s.daily_budget_cny) * 100) : 0;
    $("budgetFill").style.width = `${pct.toFixed(1)}%`;

    body.innerHTML = d.items.length ? d.items.map((it) => {
      const statusHtml = it.refused
        ? '<span class="tag-chip" style="background:var(--amber-soft);color:#fcd34d;border-color:rgba(245,158,11,0.35);">安全拒答</span>'
        : (it.rerank_degraded
          ? '<span class="tag-chip" style="background:var(--rose-soft);color:#fda4af;border-color:rgba(244,63,94,0.35);">降级</span>'
          : '<span class="tag-chip">正常</span>');
      return `<tr>
        <td style="font-family:var(--mono);">${esc(formatBeijingTime(it.created_at))}</td>
        <td><span class="mini-pill">${esc(it.config_mode)}</span></td>
        <td>${esc(it.query.slice(0, 32))}${it.query.length > 32 ? "…" : ""}</td>
        <td style="font-family:var(--mono);">${it.total_ms} ms</td>
        <td style="font-family:var(--mono);">${it.prompt_tokens}/${it.completion_tokens}</td>
        <td style="font-family:var(--mono);">¥${Number(it.estimated_cost_cny).toFixed(5)}</td>
        <td>${statusHtml}</td>
      </tr>`;
    }).join("") : '<tr><td colspan="7" style="color:var(--muted);">暂无请求记录。</td></tr>';
  } catch (_) {}
}

/* ---------------- 事件绑定 ---------------- */
function bindEvents() {
  if (state.debug) {
    const dbg = $("debugSwitch");
    dbg.hidden = false;
    dbg.querySelectorAll(".debug-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mode = btn.dataset.mode || "config_d";
        dbg.querySelectorAll(".debug-btn").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });
  }

  $("clearSessionBtn").addEventListener("click", () => {
    setCompactConsole(false);
    $("queryInput").value = "";
    $("charCount").textContent = "0 / 500 · Ctrl+Enter 发送";
    $("answerCard").hidden = true;
    $("evidenceSection").hidden = true;
    $("evidenceList").innerHTML = "";
    hidePopover();
    $("queryInput").focus();
  });

  $("queryInput").addEventListener("input", (e) => {
    const val = e.target.value;
    $("charCount").textContent = `${val.length} / 500 · Ctrl+Enter 发送`;
    autoDetectCompany(val, true);
  });
  $("queryInput").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") submitQA();
  });
  $("askBtn").addEventListener("click", submitQA);

  const ansCard = $("answerCard");
  ansCard.addEventListener("click", (e) => {
    const pill = e.target.closest(".cite-pill");
    if (!pill) return;
    hidePopover();
    jumpToEvidence(
      pill.dataset.citeCompany || "",
      Number(pill.dataset.citeStart || 0),
      Number(pill.dataset.citeEnd || pill.dataset.citeStart || 0),
    );
  });
  ansCard.addEventListener("mouseover", (e) => {
    const pill = e.target.closest(".cite-pill");
    if (pill) showPopoverForPill(pill);
  });
  ansCard.addEventListener("mouseout", (e) => {
    if (e.target.closest(".cite-pill")) hidePopover();
  });

  document.querySelectorAll("#traceModeFilter .filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.traceMode = btn.dataset.tmode || "";
      document.querySelectorAll("#traceModeFilter .filter-pill").forEach((x) => {
        x.classList.toggle("active", x === btn);
      });
      loadTraces();
    });
  });
  $("refreshTracesBtn").addEventListener("click", loadTraces);
}

renderPresets();
renderCompanyPills();
renderAblationBars();
initHeroWord();
bindEvents();
initRouter();
loadMeta();
