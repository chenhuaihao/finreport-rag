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
  { label: "端到端回答正确率（34 题）", a: 58.8, d: 94.1, delta: "58.8% → 94.1%" },
  { label: "表格数值题正确率（14 题）", a: 35.7, d: 100.0, delta: "35.7% → 100.0%" },
  { label: "跨章节综合题正确率（8 题）", a: 37.5, d: 87.5, delta: "37.5% → 87.5%" },
  { label: "可答题误拒率（越低越好）", a: 32.4, d: 2.9, delta: "32.4% ↓ 2.9%" },
];

const VALID_VIEWS = new Set(["home", "workbench", "eval"]);
const DEFAULT_COMPANIES = ["比亚迪", "汇川技术", "迈瑞医疗"];
const COMPANY_KEYWORDS = [
  ["比亚迪", "比亚迪"],
  ["汇川", "汇川技术"],
  ["迈瑞", "迈瑞医疗"],
];
const COMPANY_EXAMPLES = {
  "比亚迪": { short: "季度扣非净利润是多少？", presetIdx: 0 },
  "汇川技术": { short: "联合动力营收与现金流影响？", presetIdx: 1 },
  "迈瑞医疗": { short: "监护仪产销量大降的原因？", presetIdx: 2 },
};

const state = {
  view: "home",
  company: "比亚迪",
  year: "2025",
  mode: "config_d",
  debug: new URLSearchParams(location.search).get("debug") === "1",
  traceMode: "",
  traceStatus: "all",
  traceItems: [],
  tracePage: 1,
  tracePageSize: 8,
  openTraceId: null,
  evalTab: "ablation",
  docs: [],
  companies: [...DEFAULT_COMPANIES],
  evidences: [],
  sortedEvidences: [],
  activeEvIdx: 0,
  hitNums: [],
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

let heroDemoCtrl = null;
let corpusObserver = null;
let corpusDelayResetTimer = null;

function isCorpusBelowViewport(strip) {
  if (!strip) return false;
  return strip.getBoundingClientRect().top >= window.innerHeight - 10;
}

function resetCorpusCards() {
  clearTimeout(corpusDelayResetTimer);
  document.querySelectorAll("#corpusStrip .corpus-card.stagger-item").forEach((el) => {
    el.style.transitionDelay = "";
    el.classList.remove("is-visible", "is-settled");
  });
}

function syncCorpusResetOnScroll() {
  if (state.view !== "home" || prefersReducedMotion()) return;
  const strip = $("corpusStrip");
  if (!strip || !isCorpusBelowViewport(strip)) return;
  const hasVisible = strip.querySelector(".corpus-card.stagger-item.is-visible");
  if (hasVisible) resetCorpusCards();
}

function syncScrollCue() {
  const cue = $("scrollCue");
  if (!cue) return;
  cue.classList.toggle("is-hidden", state.view !== "home" || window.scrollY > 30);
}

function initScrollCue() {
  const cue = $("scrollCue");
  if (!cue) return;
  cue.addEventListener("click", () => {
    const strip = $("corpusStrip");
    if (!strip) return;
    strip.scrollIntoView({
      behavior: prefersReducedMotion() ? "auto" : "smooth",
      block: "center",
    });
  });
  window.addEventListener("scroll", () => {
    syncScrollCue();
    syncCorpusResetOnScroll();
  }, { passive: true });
  syncScrollCue();
}

/* ---------------- 鼠标边框微光（Spotlight Border）---------------- */
function initSpotlight() {
  if (prefersReducedMotion()) return;
  document.addEventListener("pointermove", (e) => {
    const el = e.target && e.target.closest ? e.target.closest(".spotlight") : null;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    el.style.setProperty("--mx", `${(e.clientX - rect.left).toFixed(1)}px`);
    el.style.setProperty("--my", `${(e.clientY - rect.top).toFixed(1)}px`);
  });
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
  syncScrollCue();
  if (target === "home") {
    if (window.scrollY <= 30) {
      resetCorpusCards();
    }
    observeCorpusStagger();
  } else {
    if (corpusObserver) {
      corpusObserver.disconnect();
      corpusObserver = null;
    }
    clearTimeout(corpusDelayResetTimer);
  }
  if (heroDemoCtrl) {
    if (target === "home") heroDemoCtrl.resume();
    else heroDemoCtrl.suspend();
  }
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

function initHeroDemo() {
  const demo = $("heroDemo");
  const qEl = $("demoQuestion");
  const caretEl = $("demoCaret");
  if (!demo || !qEl || !caretEl) return null;

  const DEMO_QUERY = "比亚迪 2025 年第二季度和第四季度扣非净利润各是多少？";
  const chars = Array.from(DEMO_QUERY);
  const segEls = Array.from(demo.querySelectorAll(".demo-seg"));
  const citeEls = Array.from(demo.querySelectorAll(".demo-cite"));
  const rowEls = Array.from(demo.querySelectorAll(".paper-row[data-paper-row]"));

  let timers = [];
  let paused = false;
  let resumeTimer = null;

  const clearDemoTimers = () => {
    timers.forEach(clearTimeout);
    timers = [];
  };
  const scheduleDemo = (fn, ms) => {
    timers.push(setTimeout(fn, ms));
  };
  const clearRowFocus = () => {
    demo.classList.remove("has-focus");
    rowEls.forEach((el) => el.classList.remove("is-focused"));
  };

  const showCompleteState = () => {
    clearDemoTimers();
    qEl.textContent = DEMO_QUERY;
    caretEl.hidden = true;
    segEls.forEach((el) => el.classList.add("is-visible"));
    citeEls.forEach((el) => el.classList.remove("is-flash"));
    rowEls.forEach((el) => el.classList.add("is-lit"));
  };

  const focusRow = (rowKey) => {
    showCompleteState();
    if (!rowKey) {
      clearRowFocus();
      return;
    }
    demo.classList.add("has-focus");
    rowEls.forEach((el) => el.classList.toggle("is-focused", el.dataset.paperRow === rowKey));
  };

  const runCycle = () => {
    clearDemoTimers();
    if (paused || state.view !== "home" || document.hidden || prefersReducedMotion()) {
      showCompleteState();
      return;
    }

    clearRowFocus();
    qEl.textContent = "";
    caretEl.hidden = false;
    segEls.forEach((el) => el.classList.remove("is-visible"));
    citeEls.forEach((el) => el.classList.remove("is-flash"));
    rowEls.forEach((el) => el.classList.remove("is-lit"));

    const charInterval = Math.floor(1250 / Math.max(chars.length, 1));
    chars.forEach((_, idx) => {
      scheduleDemo(() => {
        qEl.textContent = chars.slice(0, idx + 1).join("");
      }, idx * charInterval);
    });

    scheduleDemo(() => {
      caretEl.hidden = true;
      const segQ2 = demo.querySelector('.demo-seg[data-demo-seg="q2"]');
      if (segQ2) segQ2.classList.add("is-visible");
    }, 1350);

    scheduleDemo(() => {
      const segQ4 = demo.querySelector('.demo-seg[data-demo-seg="q4"]');
      if (segQ4) segQ4.classList.add("is-visible");
    }, 1800);

    scheduleDemo(() => {
      const citeQ2 = demo.querySelector('.demo-cite[data-demo-row="q2"]');
      if (citeQ2) citeQ2.classList.add("is-flash");
    }, 2250);

    scheduleDemo(() => {
      const citeQ4 = demo.querySelector('.demo-cite[data-demo-row="q4"]');
      if (citeQ4) citeQ4.classList.add("is-flash");
    }, 2600);

    scheduleDemo(() => {
      const rowQ2 = demo.querySelector('.paper-row[data-paper-row="q2"]');
      if (rowQ2) rowQ2.classList.add("is-lit");
    }, 2950);

    scheduleDemo(() => {
      const rowQ4 = demo.querySelector('.paper-row[data-paper-row="q4"]');
      if (rowQ4) rowQ4.classList.add("is-lit");
    }, 3400);

    scheduleDemo(runCycle, 5600);
  };

  demo.addEventListener("mouseenter", () => {
    paused = true;
    clearTimeout(resumeTimer);
    showCompleteState();
  });
  demo.addEventListener("mouseleave", () => {
    clearTimeout(resumeTimer);
    clearRowFocus();
    paused = false;
    if (!prefersReducedMotion() && state.view === "home" && !document.hidden) {
      resumeTimer = setTimeout(runCycle, 1600);
    }
  });

  citeEls.forEach((btn) => {
    const rowKey = btn.dataset.demoRow || "";
    const enter = () => {
      paused = true;
      clearTimeout(resumeTimer);
      focusRow(rowKey);
    };
    const leave = () => {
      clearRowFocus();
    };
    btn.addEventListener("mouseenter", enter);
    btn.addEventListener("focus", enter);
    btn.addEventListener("click", enter);
    btn.addEventListener("mouseleave", leave);
    btn.addEventListener("blur", leave);
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearDemoTimers();
      clearTimeout(resumeTimer);
    } else if (!paused && state.view === "home" && !prefersReducedMotion()) {
      clearTimeout(resumeTimer);
      resumeTimer = setTimeout(runCycle, 500);
    }
  });

  if (prefersReducedMotion()) {
    showCompleteState();
  } else if (state.view === "home") {
    runCycle();
  } else {
    showCompleteState();
  }

  return {
    suspend() {
      clearTimeout(resumeTimer);
      showCompleteState();
      clearRowFocus();
    },
    resume() {
      clearTimeout(resumeTimer);
      if (!paused && !prefersReducedMotion() && !document.hidden) {
        runCycle();
      } else {
        showCompleteState();
      }
    },
  };
}

/* ---------------- 公司选择与可重复错峰入场 ---------------- */
function observeCorpusStagger() {
  if (corpusObserver) {
    corpusObserver.disconnect();
    corpusObserver = null;
  }
  clearTimeout(corpusDelayResetTimer);
  const strip = $("corpusStrip");
  const cards = Array.from(document.querySelectorAll("#corpusStrip .corpus-card.stagger-item"));
  if (!strip || !cards.length) return;

  const revealAll = (immediate) => {
    if (cards.every((el) => el.classList.contains("is-visible"))) return;
    clearTimeout(corpusDelayResetTimer);
    cards.forEach((el) => {
      el.style.transitionDelay = "";
      el.classList.remove("is-settled");
      el.classList.add("is-visible");
      if (immediate) el.classList.add("is-settled");
    });
    if (!immediate) {
      corpusDelayResetTimer = setTimeout(() => {
        cards.forEach((el) => {
          if (el.classList.contains("is-visible")) el.classList.add("is-settled");
        });
      }, 950);
    }
  };

  if (prefersReducedMotion() || typeof IntersectionObserver === "undefined") {
    revealAll(true);
    return;
  }
  if (state.view !== "home") return;

  corpusObserver = new IntersectionObserver((entries) => {
    if (state.view !== "home" || !entries.length) return;
    const entry = entries[entries.length - 1];
    if (entry.isIntersecting && entry.intersectionRatio >= 0.25) {
      revealAll(false);
    } else if ((!entry.isIntersecting || entry.intersectionRatio === 0) && entry.boundingClientRect.top >= window.innerHeight - 10) {
      resetCorpusCards();
    }
  }, { threshold: [0, 0.25], rootMargin: "0px" });
  corpusObserver.observe(strip);
}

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
    const ex = COMPANY_EXAMPLES[c];
    const exText = ex ? `例：${ex.short}` : "点击查看该公司 2025 年报";
    const goText = ex ? "试问 →" : "去提问 →";
    return `<button type="button" class="glass-card spotlight corpus-card stagger-item" data-jump-company="${esc(c)}">
      <div class="corpus-card-head">
        <span class="corpus-title">${esc(c)}</span>
        <span class="corpus-meta">2025 年报 · ${esc(pages)}</span>
      </div>
      <div class="corpus-q">
        <span class="corpus-q-text">${esc(exText)}</span>
        <span class="corpus-go">${goText}</span>
      </div>
    </button>`;
  }).join("");
  strip.querySelectorAll("[data-jump-company]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const comp = btn.dataset.jumpCompany || state.companies[0];
      const ar = (byCompany.get(comp) || []).find((x) => x.doc_type === "annual_report");
      state.company = comp;
      if (ar && ar.fiscal_year) state.year = String(ar.fiscal_year);
      renderCompanyPills();
      switchView("workbench");
      resetWorkbenchResult(false);
      const ex = COMPANY_EXAMPLES[comp];
      const input = $("queryInput");
      if (ex && PRESETS[ex.presetIdx]) {
        input.value = PRESETS[ex.presetIdx].query;
      } else {
        input.value = "";
      }
      $("charCount").textContent = `${input.value.length} / 500 · Ctrl+Enter 发送`;
      input.focus();
    });
  });
  observeCorpusStagger();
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

function formatInlineProse(escapedSegment) {
  return formatReadableYuan(escapedSegment).replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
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
      out += formatInlineProse(line.slice(last, m.index));
      const [full, comp, p1, p2] = m;
      const key = `${comp}#${p1}`;
      const valid = citeMap.has(key) ? citeMap.get(key) : true;
      const endPage = p2 || p1;
      out += `<button type="button" class="cite-pill${valid ? "" : " invalid"}" data-cite-company="${comp}" data-cite-start="${p1}" data-cite-end="${endPage}" data-valid="${valid ? "1" : "0"}">${full}${valid ? " ✓" : " ⚠"}</button>`;
      last = citeRe.lastIndex;
    }
    out += formatInlineProse(line.slice(last));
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

function stripMetadataPrefixLines(rawText) {
  const lines = String(rawText || "").split(/\r?\n/);
  let i = 0;
  while (i < lines.length) {
    const t = lines[i].trim();
    if (!t) {
      i += 1;
      continue;
    }
    if (/^\[[^\]\n]+\|[^\]\n]+\]$/.test(t)) {
      i += 1;
      continue;
    }
    break;
  }
  return lines.slice(i).join("\n");
}

function hasMarkdownTable(rawText) {
  const lines = String(rawText || "").split(/\r?\n/);
  for (let i = 0; i + 1 < lines.length; i += 1) {
    if (lines[i].includes("|") && isSepRow(lines[i + 1])) return true;
  }
  return false;
}

function isTableEvidence(ev) {
  return ev.content_type === "table" || ev.content_type === "tabular_row" || hasMarkdownTable(ev.snippet);
}

function getEvidenceBadge(ev) {
  if (ev.content_type === "tabular_row") {
    return { cls: "table", label: "财务附表", tabLabel: "附表" };
  }
  if (isTableEvidence(ev)) {
    return { cls: "table", label: "财务表格", tabLabel: "表格" };
  }
  return { cls: "text", label: "年报正文", tabLabel: "正文" };
}

function cellMatchesHit(rawCell, hitNums) {
  if (!hitNums.length) return false;
  const plain = rawCell.replace(/,/g, "").replace(/\.00\b/, "");
  return hitNums.some((n) => n.length >= 4 && plain.includes(n));
}

function isShortMetricLabel(text) {
  const t = text.trim();
  if (!t || t.length > 24) return false;
  if (/[。！？；：.,!?;:]$/.test(t)) return false;
  if (/^[-+]?[\d,.]+(?:\s*%)?$/.test(t)) return false;
  return true;
}

function isStandaloneValueLine(text) {
  const t = text.trim();
  if (!t) return false;
  return /^[-+]?[\d,]+(?:\.\d+)?(?:\s*(?:%|元|万元|亿元|股|人|项|家|个|件|台|套))?$/.test(t) || t === "—" || t === "-";
}

function renderProseBlocks(proseLines, hitNums) {
  const out = [];
  let paraBuf = [];
  let inWrap = false;

  const openWrap = () => {
    if (!inWrap) {
      out.push('<div class="insp-prose-wrap">');
      inWrap = true;
    }
  };
  const closeWrap = () => {
    if (inWrap) {
      out.push("</div>");
      inWrap = false;
    }
  };
  const flushPara = () => {
    if (!paraBuf.length) return;
    openWrap();
    for (const p of paraBuf) {
      const safe = esc(p).replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
      if (safe.trim()) out.push(`<p class="insp-para">${safe}</p>`);
    }
    paraBuf = [];
  };

  let idx = 0;
  while (idx < proseLines.length) {
    const rawLine = proseLines[idx];
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushPara();
      idx += 1;
      continue;
    }

    const sub = trimmed.match(/^\*\*([^*\n]+)\*\*$/);
    if (sub) {
      flushPara();
      closeWrap();
      out.push(`<div class="insp-subhead">${esc(sub[1].trim())}</div>`);
      idx += 1;
      continue;
    }

    const nextTrimmed = idx + 1 < proseLines.length ? proseLines[idx + 1].trim() : "";
    if (isShortMetricLabel(trimmed) && isStandaloneValueLine(nextTrimmed)) {
      flushPara();
      closeWrap();
      const hit = cellMatchesHit(nextTrimmed, hitNums);
      out.push(
        `<div class="insp-kv${hit ? " is-hit" : ""}">` +
        `<span>${esc(trimmed)}</span>` +
        `<span class="insp-kv-val">${esc(nextTrimmed)}</span>` +
        `</div>`
      );
      idx += 2;
      continue;
    }

    const isNewBullet = /^([（(]?[0-9一二三四五六七八九十]+[)）、.]|[•\-·■▪])/.test(trimmed);
    const prevEnded = paraBuf.length > 0 && /[。！？；：.!?:]$/.test(paraBuf[paraBuf.length - 1]);
    if (!paraBuf.length || isNewBullet || prevEnded) {
      paraBuf.push(trimmed);
    } else if (/[A-Za-z0-9]$/.test(paraBuf[paraBuf.length - 1]) && /^[A-Za-z0-9]/.test(trimmed)) {
      paraBuf[paraBuf.length - 1] += ` ${trimmed}`;
    } else {
      paraBuf[paraBuf.length - 1] += trimmed;
    }
    idx += 1;
  }

  flushPara();
  closeWrap();
  return out.join("");
}

function renderSnippetHtml(rawText, hitNums) {
  const cleaned = stripMetadataPrefixLines(rawText);
  const lines = cleaned.split(/\r?\n/);
  const parts = [];
  let proseBuf = [];

  const flushProse = () => {
    if (!proseBuf.length) return;
    const html = renderProseBlocks(proseBuf, hitNums);
    if (html) parts.push(html);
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
      parts.push(`<div class="insp-table-wrap"><table class="insp-table"><thead><tr>${thHtml}</tr></thead><tbody>${tbHtml}</tbody></table></div>`);
      continue;
    }
    proseBuf.push(lines[i]);
    i += 1;
  }
  flushProse();
  return parts.join("") || '<div class="insp-prose-wrap"><p class="insp-para">（空内容）</p></div>';
}

/* ---------------- 证据排序、单卡切换与引用联动 ---------------- */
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

function buildSortedEvidences(evidences, rawAnswer) {
  const ranges = collectAnswerCiteRanges(rawAnswer);
  return (evidences || []).map((ev, origIdx) => {
    const exact = ranges.some((r) => (
      ev.company === r.company && ev.page_no === r.start && ev.page_end === r.end
    ));
    const overlap = isEvidenceCited(ev, ranges);
    const isTabularCsv = ev.content_type === "tabular_row";
    const isPrimaryTable = !isTabularCsv && (ev.content_type === "table" || hasMarkdownTable(ev.snippet));
    let priority = 8;
    if (exact && isPrimaryTable) priority = 0;
    else if (overlap && isPrimaryTable) priority = 1;
    else if (exact && isTabularCsv) priority = 2;
    else if (overlap && isTabularCsv) priority = 3;
    else if (exact) priority = 4;
    else if (overlap) priority = 5;
    else if (isPrimaryTable) priority = 6;
    else if (isTabularCsv) priority = 7;
    return { ev, cited: overlap, isTable: isPrimaryTable || isTabularCsv, priority, origIdx };
  }).sort((a, b) => a.priority - b.priority || a.origIdx - b.origIdx);
}

function renderEvidenceTabs() {
  const box = $("evidenceTabs");
  if (!box) return;
  box.innerHTML = state.sortedEvidences.map((item, idx) => {
    const { ev, cited } = item;
    const pages = ev.page_end > ev.page_no ? `P.${ev.page_no}-${ev.page_end}` : `P.${ev.page_no}`;
    const badge = getEvidenceBadge(ev);
    const active = idx === state.activeEvIdx;
    const dot = cited ? '<span class="ev-tab-dot" aria-hidden="true"></span>' : "";
    return `<button type="button" class="ev-tab${active ? " active" : ""}" role="tab" aria-selected="${active ? "true" : "false"}" data-ev-idx="${idx}">${dot}<span>${esc(pages)} · ${esc(badge.tabLabel)}</span></button>`;
  }).join("");
}

function renderActiveEvidence(flash = false) {
  const stage = $("evidenceStage");
  const meta = $("inspectorMeta");
  if (!stage || !meta) return;
  const item = state.sortedEvidences[state.activeEvIdx];
  if (!item) {
    meta.innerHTML = "";
    stage.innerHTML = "";
    return;
  }
  const { ev } = item;
  const pages = ev.page_end > ev.page_no ? `P.${ev.page_no}-${ev.page_end}` : `P.${ev.page_no}`;
  const badge = getEvidenceBadge(ev);
  const debugScore = state.debug ? ` · ${Number(ev.score).toFixed(4)}` : "";

  meta.innerHTML =
    `<span>${esc(ev.company)} · ${pages}${esc(debugScore)}</span>` +
    `<span class="insp-kind ${badge.cls}">${esc(badge.label)}</span>`;

  const secHtml = ev.section ? `<div class="insp-sec-line">${esc(ev.section)}</div>` : "";
  stage.innerHTML = `${secHtml}${renderSnippetHtml(ev.snippet, state.hitNums)}`;
  stage.scrollTop = 0;

  if (flash) {
    const pane = $("evidenceSection");
    if (pane) {
      pane.classList.remove("flash-highlight");
      void pane.offsetWidth;
      pane.classList.add("flash-highlight");
    }
    const hitEl = stage.querySelector("tr.row-hit, .insp-kv.is-hit");
    if (hitEl) {
      hitEl.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "nearest" });
    }
  }
}

function jumpToEvidence(company, startPage, endPage) {
  if (!state.sortedEvidences.length) return;
  let idx = state.sortedEvidences.findIndex(({ ev }) => (
    ev.company === company && ev.page_no <= endPage && ev.page_end >= startPage
  ));
  if (idx < 0) {
    idx = state.sortedEvidences.findIndex(({ ev }) => (
      ev.page_no <= endPage && ev.page_end >= startPage
    ));
  }
  if (idx < 0) return;

  state.activeEvIdx = idx;
  renderEvidenceTabs();
  renderActiveEvidence(true);
  $("evidenceSection").scrollIntoView({
    behavior: prefersReducedMotion() ? "auto" : "smooth",
    block: "nearest",
  });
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

  const cleanText = stripMetadataPrefixLines(ev.snippet)
    .replace(/\*\*([^*\n]+)\*\*/g, "$1")
    .replace(/\|/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  const excerpt = cleanText.slice(0, 150) + (cleanText.length > 150 ? "…" : "");
  const pageTxt = ev.page_end > ev.page_no ? `P.${ev.page_no}-${ev.page_end}` : `P.${ev.page_no}`;
  pop.innerHTML =
    `<div class="pop-head">${esc(ev.company)} · ${pageTxt} · ${esc(ev.section || ev.doc_id)}</div>` +
    `<div class="pop-snippet">${esc(excerpt)}</div>` +
    `<div class="pop-foot">${valid ? "✓ 页码已核验落在本次召回原页范围内 · 点击切换右侧原页" : "⚠ 该页码超出本次召回范围"}</div>`;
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
  $("qaFlow").classList.toggle("has-result", compact);
  $("qaConsole").classList.toggle("compact", compact);
  $("clearSessionBtn").hidden = !compact;
}

function resetWorkbenchResult(clearInput = true) {
  setCompactConsole(false);
  const grid = $("qaResultGrid");
  grid.hidden = true;
  grid.classList.remove("single-col");
  $("answerCard").hidden = true;
  $("evidenceSection").hidden = true;
  $("evidenceTabs").innerHTML = "";
  $("inspectorMeta").innerHTML = "";
  $("evidenceStage").innerHTML = "";
  state.evidences = [];
  state.sortedEvidences = [];
  state.activeEvIdx = 0;
  state.hitNums = [];
  state.citations = [];
  if (clearInput) {
    $("queryInput").value = "";
    $("charCount").textContent = "0 / 500 · Ctrl+Enter 发送";
  }
  hidePopover();
}

function showWorkbenchAlert(message, compact = true) {
  setCompactConsole(compact);
  const grid = $("qaResultGrid");
  grid.hidden = false;
  grid.classList.add("single-col");
  $("answerCard").hidden = false;
  $("answerCard").classList.add("in-view");
  $("alertArea").innerHTML = `<div class="alert-banner error">${esc(message)}</div>`;
  $("answerBody").textContent = "";
  $("traceToggle").hidden = true;
  $("evidenceSection").hidden = true;
  $("evidenceTabs").innerHTML = "";
  $("inspectorMeta").innerHTML = "";
  $("evidenceStage").innerHTML = "";
}

function renderQAResult(data) {
  setCompactConsole(true);
  const grid = $("qaResultGrid");
  grid.hidden = false;
  const card = $("answerCard");
  card.hidden = false;
  card.classList.remove("in-view");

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
    `策略 ${data.mode} · 总耗时 ${t.total_ms ?? 0} ms（BM25 ${t.bm25_ms ?? 0} / Embed ${t.embed_ms ?? 0} / Vector ${t.vector_ms ?? 0} / Rerank ${t.rerank_ms ?? 0} / LLM ${t.llm_ms ?? 0}） · ` +
    `Tokens ${u.prompt_tokens ?? 0}/${u.completion_tokens ?? 0} · 估算 ¥${Number(u.estimated_cost_cny ?? 0).toFixed(5)}`;

  state.evidences = data.evidences || [];
  state.citations = data.citations || [];
  state.hitNums = extractHitNumbers(data.answer);
  state.sortedEvidences = buildSortedEvidences(state.evidences, data.answer);
  state.activeEvIdx = 0;

  const evSec = $("evidenceSection");
  if (!state.sortedEvidences.length) {
    grid.classList.add("single-col");
    evSec.hidden = true;
    $("evidenceTabs").innerHTML = "";
    $("inspectorMeta").innerHTML = "";
    $("evidenceStage").innerHTML = "";
  } else {
    grid.classList.remove("single-col");
    evSec.hidden = false;
    renderEvidenceTabs();
    renderActiveEvidence(false);
  }

  observeReveals($("view-workbench"));
  card.classList.add("in-view");
}

async function submitQA() {
  if (state.busy) return;
  const input = $("queryInput");
  const query = input.value.trim();
  if (!query) {
    showWorkbenchAlert("请输入问题内容后再提交。", false);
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
    let resp;
    try {
      resp = await fetch("/api/qa", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          company: state.company || null,
          fiscal_year: state.year ? Number(state.year) : null,
          mode: state.mode,
        }),
      });
    } catch (_) {
      stopProgressSteps();
      showWorkbenchAlert("网络请求失败，请检查服务是否正常运行。", true);
      return;
    }

    const data = await resp.json().catch(() => ({}));
    stopProgressSteps();
    if (!resp.ok) {
      showWorkbenchAlert(`请求拦截或失败（HTTP ${resp.status}）：${data.message || data.detail || "请稍后重试"}`, true);
      return;
    }
    try {
      renderQAResult(data);
    } catch (err) {
      console.error("renderQAResult failed:", err);
      showWorkbenchAlert("结果渲染异常，请刷新页面重试（详见浏览器控制台）。", true);
    }
  } finally {
    state.busy = false;
    btn.disabled = false;
    btn.textContent = "提问";
  }
}

/* ---------------- 评测页与实时观测瀑布图 ---------------- */
function renderAblationBars() {
  const box = $("ablationBars");
  if (!box) return;
  box.innerHTML = ABLATION_BARS.map((m) =>
    `<div class="bar-row">
      <div class="bar-head"><span>${esc(m.label)}</span><span class="bar-delta">${esc(m.delta)}</span></div>
      <div class="bar-pair">
        <div class="bar-line"><span class="bar-tag">A</span><div class="bar-track"><div class="bar-a" data-pct="${m.a}" style="width:0%;"></div></div><span class="bar-pct">${m.a}%</span></div>
        <div class="bar-line"><span class="bar-tag" style="color:var(--hl-text);">D</span><div class="bar-track"><div class="bar-d" data-pct="${m.d}" style="width:0%;"></div></div><span class="bar-pct" style="color:var(--text);font-weight:700;">${m.d}%</span></div>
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

function fmtSec(ms) {
  return `${(Number(ms || 0) / 1000).toFixed(2)}s`;
}

function fmtTokensCompact(n) {
  const num = Number(n || 0);
  if (num >= 1000) return `${(num / 1000).toFixed(1)}k`;
  return String(num);
}

function renderWaterfallRow(it) {
  const stages = [
    { key: "bm25", label: "BM25", ms: Number(it.bm25_ms || 0) },
    { key: "embed", label: "Embed", ms: Number(it.embed_ms || 0) },
    { key: "vector", label: "Vector", ms: Number(it.vector_ms || 0) },
    { key: "rerank", label: "Rerank", ms: Number(it.rerank_ms || 0) },
    { key: "llm", label: "LLM", ms: Number(it.llm_ms || 0) },
  ];
  const stageSum = stages.reduce((acc, s) => acc + s.ms, 0);
  const total = Math.max(Number(it.total_ms || 0), stageSum, 1);

  const stackHtml = stages.map((s) => {
    const w = (s.ms / total) * 100;
    return w > 0 ? `<span class="wf-${s.key}" style="width:${w.toFixed(2)}%" title="${s.label} ${s.ms.toFixed(1)} ms"></span>` : "";
  }).join("");

  let cursor = 0;
  const itemsHtml = stages.map((s) => {
    const left = Math.min(98, (cursor / total) * 100);
    const rawW = (s.ms / total) * 100;
    const w = s.ms > 0 ? Math.max(2, Math.min(100 - left, rawW)) : 0;
    cursor += s.ms;
    return `<div class="wf-item">
      <div class="wf-item-head"><span>${s.label}</span><span>${s.ms.toFixed(1)} ms</span></div>
      <div class="wf-item-track"><span class="wf-item-bar wf-${s.key}" style="left:${left.toFixed(2)}%;width:${w.toFixed(2)}%"></span></div>
    </div>`;
  }).join("");

  return `<tr class="wf-row"><td colspan="7"><div class="wf-box"><div class="wf-stack">${stackHtml}</div><div class="wf-stages">${itemsHtml}</div></div></td></tr>`;
}

function renderTracesTable() {
  const body = $("tracesBody");
  if (!body) return;
  const filtered = state.traceItems.filter((it) => {
    if (state.traceStatus === "normal") return !it.refused;
    if (state.traceStatus === "refused") return Boolean(it.refused);
    return true;
  });

  const totalPages = Math.max(1, Math.ceil(filtered.length / state.tracePageSize));
  if (state.tracePage > totalPages) state.tracePage = totalPages;
  const start = (state.tracePage - 1) * state.tracePageSize;
  const slice = filtered.slice(start, start + state.tracePageSize);

  $("tracesPrevBtn").disabled = state.tracePage <= 1;
  $("tracesNextBtn").disabled = state.tracePage >= totalPages;
  $("tracesPageInfo").textContent = `${state.tracePage} / ${totalPages}（${filtered.length} 条）`;

  if (!slice.length) {
    body.innerHTML = '<tr><td colspan="7" style="color:var(--muted);">暂无符合条件的记录。</td></tr>';
    return;
  }

  body.innerHTML = slice.map((it) => {
    const isOpen = state.openTraceId === it.trace_id;
    const modeHtml = it.config_mode === "config_d"
      ? '<span class="mode-plain">config_d</span>'
      : `<span class="mode-alt">${esc(it.config_mode)}</span>`;

    const totalMs = Number(it.total_ms || 0);
    const latCls = totalMs < 1500 ? "lat-fast" : (totalMs <= 2500 ? "lat-mid" : "lat-slow");
    const latPct = Math.max(8, Math.min(100, Math.round((totalMs / 3000) * 100)));

    const statusHtml = it.refused
      ? '<span class="tag-chip" style="background:var(--amber-soft);color:#fcd34d;border-color:rgba(245,158,11,0.35);">安全拒答</span>'
      : (it.rerank_degraded
        ? '<span class="tag-chip" style="background:var(--rose-soft);color:#fda4af;border-color:rgba(244,63,94,0.35);">降级</span>'
        : '<span class="tag-chip">正常</span>');

    const rowHtml = `<tr class="trace-row${isOpen ? " is-open" : ""}" data-trace-id="${esc(it.trace_id)}" title="点击展开阶段耗时瀑布图">
      <td style="font-family:var(--mono);white-space:nowrap;">${esc(formatBeijingTime(it.created_at))}</td>
      <td>${modeHtml}</td>
      <td>${esc(it.query.slice(0, 32))}${it.query.length > 32 ? "…" : ""}</td>
      <td><div class="lat-cell"><span>${fmtSec(totalMs)}</span><span class="lat-bar"><span class="lat-fill ${latCls}" style="width:${latPct}%"></span></span></div></td>
      <td style="font-family:var(--mono);white-space:nowrap;">${fmtTokensCompact(it.prompt_tokens)} ↑ · ${fmtTokensCompact(it.completion_tokens)} ↓</td>
      <td style="font-family:var(--mono);white-space:nowrap;">¥${Number(it.estimated_cost_cny || 0).toFixed(5)}</td>
      <td>${statusHtml}</td>
    </tr>`;
    return isOpen ? rowHtml + renderWaterfallRow(it) : rowHtml;
  }).join("");
}

async function loadTraces() {
  const body = $("tracesBody");
  if (!body) return;
  try {
    const qs = new URLSearchParams({ limit: "100", offset: "0" });
    if (state.traceMode) qs.set("mode", state.traceMode);
    const r = await fetch(`/api/traces?${qs.toString()}`);
    if (!r.ok) return;
    const d = await r.json();
    const s = d.summary || {};
    const tot = (s.stages && s.stages.total_ms) || { avg_ms: 0, p95_ms: 0 };

    $("trTodayCount").textContent = String(s.today_count ?? 0);
    $("trLatency").textContent = `${fmtSec(tot.avg_ms)} / ${fmtSec(tot.p95_ms)}`;
    $("trRefusal").textContent = `${s.refusal_count ?? 0} 次 (${((s.refusal_rate ?? 0) * 100).toFixed(1)}%)`;
    $("trBudget").textContent = `¥${Number(s.today_cost_cny || 0).toFixed(4)} / ¥${Number(s.daily_budget_cny || 1).toFixed(2)}`;
    const pct = s.daily_budget_cny > 0 ? Math.min(100, (s.today_cost_cny / s.daily_budget_cny) * 100) : 0;
    $("budgetFill").style.width = `${pct.toFixed(1)}%`;

    state.traceItems = d.items || [];
    state.tracePage = 1;
    state.openTraceId = null;
    renderTracesTable();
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
    resetWorkbenchResult(true);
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

  $("evidenceTabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-ev-idx]");
    if (!btn) return;
    const idx = Number(btn.dataset.evIdx);
    if (Number.isNaN(idx) || idx < 0 || idx >= state.sortedEvidences.length) return;
    state.activeEvIdx = idx;
    renderEvidenceTabs();
    renderActiveEvidence(false);
  });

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

  document.querySelectorAll("[data-eval-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.evalTab || "ablation";
      state.evalTab = tab;
      document.querySelectorAll("[data-eval-tab]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      $("evalTabAblation").hidden = tab !== "ablation";
      $("evalTabTraces").hidden = tab !== "traces";
      if (tab === "traces") loadTraces();
    });
  });

  document.querySelectorAll("#traceStatusFilter .filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.traceStatus = btn.dataset.tstatus || "all";
      state.tracePage = 1;
      state.openTraceId = null;
      document.querySelectorAll("#traceStatusFilter .filter-pill").forEach((x) => {
        x.classList.toggle("active", x === btn);
      });
      renderTracesTable();
    });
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

  $("tracesPrevBtn").addEventListener("click", () => {
    if (state.tracePage > 1) {
      state.tracePage -= 1;
      state.openTraceId = null;
      renderTracesTable();
    }
  });
  $("tracesNextBtn").addEventListener("click", () => {
    state.tracePage += 1;
    state.openTraceId = null;
    renderTracesTable();
  });

  $("tracesBody").addEventListener("click", (e) => {
    const row = e.target.closest(".trace-row[data-trace-id]");
    if (!row) return;
    const tid = row.dataset.traceId || "";
    state.openTraceId = state.openTraceId === tid ? null : tid;
    renderTracesTable();
  });

  $("refreshTracesBtn").addEventListener("click", loadTraces);
}

initSpotlight();
renderPresets();
renderCompanyPills();
renderCorpusStrip();
renderAblationBars();
bindEvents();
initRouter();
initScrollCue();
heroDemoCtrl = initHeroDemo();
loadMeta();
