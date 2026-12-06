// Kalman Pairs Terminal - UI. Live numerics come from ./kpt.js; study and pair results from ./data/*.json
// (derived analytics exported by scripts/export_web.py). Plotly (CDN) draws the charts; KaTeX renders the math tab.
import * as K from "./kpt.js?v=20261203a";

const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const cssv = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const num = (v) => v !== null && v !== undefined && Number.isFinite(+v);
const f2 = (v, d = 2) => (num(v) ? (+v).toFixed(d) : "&ndash;");
const pc = (v, d = 1) => (num(v) ? (100 * v).toFixed(d) + "%" : "&ndash;");
const FAM = {
  kalman_hedge: { label: "Kalman hedge", c: "--s1" }, static: { label: "Static OLS", c: "--s2" },
  rolling: { label: "Rolling OLS", c: "--s3" }, kalman_spread: { label: "Kalman spread", c: "--s4" },
  engle_granger: { label: "Engle-Granger", c: "--s5" },
};
const FAM_ORDER = ["kalman_hedge", "kalman_spread", "rolling", "static", "engle_granger"];
const DATA = {};
const drawn = {};
let current = "overview";

async function getJSON(path) {
  if (DATA[path]) return DATA[path];
  const r = await fetch(path, { cache: "no-cache" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  DATA[path] = decodeAll(await r.json());
  return DATA[path];
}
// arrays exported as {enc: "i16b64", scale, offset, log, data}: int16 little-endian in base64 (scripts/export_web.py)
function dec(o) {
  const bin = atob(o.data), n = bin.length >> 1, out = new Array(n);
  for (let i = 0; i < n; i++) {
    const q = ((bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8)) << 16) >> 16;
    out[i] = q === -32768 ? null : (o.log ? Math.pow(10, q / o.scale) : o.offset + q / o.scale);
  }
  return out;
}
function decodeAll(o) {
  if (Array.isArray(o)) return o.map(decodeAll);
  if (o && typeof o === "object") {
    if (o.enc === "i16b64") return dec(o);
    for (const k of Object.keys(o)) o[k] = decodeAll(o[k]);
  }
  return o;
}

// ------------------------------------------------------------------------------------------------ charts
function layout(o = {}) {
  const grid = cssv("--grid"), axis = cssv("--axis"), muted = cssv("--muted");
  const ax = { gridcolor: grid, linecolor: axis, zerolinecolor: axis, tickfont: { color: muted, size: 10.5 }, automargin: true };
  const base = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", size: 11, color: cssv("--ink-2") },
    margin: { l: 46, r: 10, t: 6, b: 28 }, showlegend: false, hovermode: "x unified",
    hoverlabel: { bgcolor: cssv("--panel"), bordercolor: axis, font: { color: cssv("--ink"), size: 11 } },
    xaxis: { ...ax }, yaxis: { ...ax },
  };
  const out = { ...base, ...o };
  out.xaxis = { ...ax, ...(o.xaxis || {}) };
  out.yaxis = { ...ax, ...(o.yaxis || {}) };
  return out;
}
function draw(id, traces, lay = {}) {
  const el = document.getElementById(id);
  if (!el || typeof Plotly === "undefined") return;
  Plotly.react(el, traces, layout(lay), { displayModeBar: false, responsive: true });
}
const ln = (x, y, color, name, o = {}) => ({ type: "scatter", mode: "lines", x, y, name, line: { color, width: 2, ...(o.line || {}) },
  hovertemplate: o.ht || `${name}: %{y:.3f}<extra></extra>`, ...o });
const band = (x, lo, hi, color, name) => [
  { type: "scatter", mode: "lines", x, y: hi, line: { width: 0 }, hoverinfo: "skip", showlegend: false },
  { type: "scatter", mode: "lines", x, y: lo, line: { width: 0 }, fill: "tonexty", fillcolor: hexA(color, 0.18),
    hoverinfo: "skip", showlegend: false, name },
];
function hexA(hex, a) {
  const h = hex.replace("#", "");
  if (h.length !== 6) return hex;
  return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4, 6), 16)},${a})`;
}
function legend(id, items) {
  const el = document.getElementById(id);
  if (!el) return;
  el.innerHTML = items.map(([l, v, dash]) => {
    const c = v.startsWith("--") ? cssv(v) : v;
    return `<span><i style="${dash ? `background:none;border-top:2px dashed ${c};height:0` : `background:${c}`}"></i>${esc(l)}</span>`;
  }).join("");
}
const hline = (y, color, dash = "dot") => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color, width: 1, dash } });
const vline = (x, color, dash = "dot") => ({ type: "line", yref: "paper", y0: 0, y1: 1, x0: x, x1: x, line: { color, width: 1, dash } });
const seqScale = () => [[0, cssv("--seq-lo")], [1, cssv("--seq-hi")]];
const divScale = () => [[0, cssv("--div-neg")], [0.5, cssv("--div-mid")], [1, cssv("--div-pos")]];

// ------------------------------------------------------------------------------------------------ shell
let lastHeight = 0;
function postHeight() {
  // measure the content, not documentElement.scrollHeight: inside an iframe that is never smaller than the frame
  // itself, so reporting it lets the parent grow the frame forever (a feedback loop)
  if (window.parent === window) return;
  const app = document.querySelector(".app");
  const h = Math.ceil(app ? app.getBoundingClientRect().height : document.body.scrollHeight) + 12;
  if (Math.abs(h - lastHeight) < 2) return;
  lastHeight = h;
  try { window.parent.postMessage({ type: "kpt:height", height: h }, "*"); } catch (e) { /* */ }
}
function setTab(name) {
  current = name;
  document.querySelectorAll("nav.tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll("section.tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${name}`));
  try { history.replaceState(null, "", `#${name}${name === "pairs" && DATA.pair ? "/" + DATA.pair : ""}`); } catch (e) { /* */ }
  renderTab(name).then(postHeight).catch((e) => showError(name, e));
}
function showError(name, e) {
  const s = document.getElementById(`tab-${name}`);
  if (s) s.insertAdjacentHTML("afterbegin", `<p class="err">Could not load: ${esc(e.message)}</p>`);
}
async function renderTab(name, force = false) {
  if (name === "overview") return renderOverview(force);
  if (name === "lab") return labRun();
  if (name === "pairs") return pairsInit(force);
  if (name === "study") return renderStudy(force);
  if (name === "data") return renderData(force);
  if (name === "math") return renderMath();
}
function applyTheme(t) {
  if (t) document.documentElement.setAttribute("data-theme", t); else document.documentElement.removeAttribute("data-theme");
  Object.keys(drawn).forEach((k) => delete drawn[k]);
  renderTab(current, true);
}

// ------------------------------------------------------------------------------------------------ overview
async function renderOverview(force) {
  if (drawn.overview && !force) return;
  const o = await getJSON("data/overview.json");
  const s = $("#tab-overview");
  const t = o.tests;
  const fams = FAM_ORDER.filter((f) => o.test_summary[f]);
  s.innerHTML = `
    <p class="lead"><b>Question.</b> ${esc(o.question)}</p>
    <p class="lead hl"><b>Answer.</b> ${esc(o.answer)}</p>
    <div class="kpis" style="margin:12px 0">${fams.map((f) => {
      const v = o.test_summary[f];
      return `<div class="kpi"><div class="k">${esc(FAM[f].label)} &middot; test</div><div class="v">${f2(v.sharpe)}</div>
        <div class="s">net Sharpe &plusmn; ${f2(v.sharpe_se)} &middot; ${esc(o.frozen[f].spec)} / ${esc(o.frozen[f].rule)}</div></div>`;
    }).join("")}</div>
    <div class="grid g2">
      <div class="panel"><h2>Pre-registered tests (CRSP, 2013-2024, net of costs)</h2>
        <div class="scroll"><table class="t"><thead><tr><th>Hypothesis</th><th class="num">Sharpe A</th><th class="num">Sharpe B</th><th class="num">A &minus; B [95% CI]</th><th class="num">Holm p</th><th>Result</th></tr></thead>
        <tbody>${t.map((r) => `<tr><td>${esc(r.hypothesis)}: ${esc(FAM[r.a].label)} vs ${esc(FAM[r.b].label)}</td>
          <td class="num">${f2(r.sharpe_a)}</td><td class="num">${f2(r.sharpe_b)}</td>
          <td class="num">${f2(r.diff)} [${f2(r.ci95[0])}, ${f2(r.ci95[1])}]</td><td class="num">${f2(r.p_holm, 3)}</td>
          <td>${r.supported ? '<span class="badge good">supported</span>' : '<span class="badge bad">not supported</span>'}</td></tr>`).join("")}</tbody></table></div>
        <p class="note">Configurations chosen on 2005-2012 validation, frozen, then run on 2013-2024 (holdout ledger in the repository). Stationary bootstrap of the Sharpe difference, Holm correction across H1-H3.</p>
        ${o.amendment ? `<details><summary>Corrected run: what changed and the first look's numbers</summary><p class="note">${esc(o.amendment.text)}</p>
          <table class="t"><thead><tr><th>First look</th><th class="num">A &minus; B</th><th class="num">Holm p</th></tr></thead><tbody>
          ${o.amendment.first_look.map((r) => `<tr><td>${esc(r.hypothesis)}: ${esc(r.a)} vs ${esc(r.b)}</td><td class="num">${f2(r.diff)}</td><td class="num">${f2(r.p_holm, 3)}</td></tr>`).join("")}</tbody></table></details>` : ""}</div>
      <div class="panel"><h2>Test-period equity, net of costs</h2><div class="legend" id="lgOvEq"></div><div id="ovEq" class="chart"></div></div>
    </div>
    <div class="panel" style="margin-top:12px"><h2>The five research questions</h2>
      <div class="findings">${o.findings.map((f) => `<div class="finding"><b>${esc(f.q)}</b> <span class="badge ev">${esc(f.evidence)}</span><p>${esc(f.a)}</p></div>`).join("")}</div></div>
    <div class="panel" style="margin-top:12px"><h2>How to read the evidence</h2>
      <p><span class="badge ev">out-of-sample test</span> pre-registered, frozen on validation, scored on the held-out test split (three times: a first look, the corrected run, and a re-run with corrected dollar volume) &middot;
      <span class="badge ev">exploratory</span> test-period analyses beyond the registered hypotheses &middot;
      <span class="badge ev">synthetic</span> generated data with a known truth &middot;
      <span class="badge ev">case study</span> hand-picked pairs: illustration only. No live trading results exist.</p></div>`;
  const eq = o.test_equity;
  draw("ovEq", fams.filter((f) => eq[f]).map((f) => ln(eq[f].dates, eq[f].equity, cssv(FAM[f].c), FAM[f].label,
    { ht: `${FAM[f].label}: %{y:.3f}<extra></extra>` })), { yaxis: { title: { text: "equity (start = 1)", font: { size: 10.5 } } } });
  legend("lgOvEq", fams.filter((f) => eq[f]).map((f) => [FAM[f].label, FAM[f].c]));
  drawn.overview = true;
}

// ------------------------------------------------------------------------------------------------ lab
let labTimer = null;
function labSchedule() { clearTimeout(labTimer); labTimer = setTimeout(labRun, 60); }
function labRun() {
  const scen = $("#labScen").value, seed = Math.max(1, +$("#labSeed").value || 1);
  const delta = 10 ** +$("#labDelta").value, rm = 10 ** +$("#labRm").value, win = +$("#labWin").value;
  const entry = +$("#labEntry").value, cost = +$("#labCost").value;
  $("#labDeltaOut").textContent = delta.toExponential(1);
  $("#labRmOut").textContent = rm.toFixed(2);
  $("#labEntryOut").textContent = entry.toFixed(2);
  $("#labCostOut").textContent = String(cost);
  const n = 1000, nf = 500;
  const sp = K.makePair(scen, n, seed);
  const kf = K.kalmanHedge(sp.y, sp.x, nf, delta, rm);
  const st = K.simpleOLS(sp.y, sp.x, 0, nf);
  const ro = K.rollingOLS(sp.y, sp.x, win, true);
  const idx = Array.from({ length: n }, (_, i) => i);
  const zS = Array.from(sp.y, (v, i) => (i < nf ? NaN : (v - st.alpha - st.beta * sp.x[i]) / st.residSd));
  const zR = Array.from(sp.y, (v, i) => (i < nf ? NaN : (v - ro.alpha[i] - ro.beta[i] * sp.x[i]) / ro.residSd[i]));
  const zK = Array.from(kf.z, (v, i) => (i < nf ? NaN : v));
  const pK = K.positions(zK, entry, 0.5, 4), pS = K.positions(zS, entry, 0.5, 4), pR = K.positions(zR, entry, 0.5, 4);
  const bS = new Float64Array(n).fill(st.beta);
  const btK = K.backtest(sp.y, sp.x, pK, kf.betaFilt, nf, cost);
  const btS = K.backtest(sp.y, sp.x, pS, bS, nf, cost);
  const btR = K.backtest(sp.y, sp.x, pR, ro.beta, nf, cost);
  const cK = cssv("--s1"), cS = cssv("--s2"), cR = cssv("--s3"), ink = cssv("--ink"), mut = cssv("--muted");
  const tr = idx.slice(nf);
  const sl = (a) => Array.from(a).slice(nf);
  // KPIs
  $("#labKpis").innerHTML = [
    ["Hedge-ratio RMSE", `${f2(K.rmse(kf.betaFilt, sp.beta, nf), 3)} / ${f2(K.rmse(ro.beta, sp.beta, nf), 3)} / ${f2(K.rmse(bS, sp.beta, nf), 3)}`, "Kalman / rolling / static (trading days)"],
    ["Net Sharpe", `${f2(btK.sharpe)} / ${f2(btR.sharpe)} / ${f2(btS.sharpe)}`, "Kalman / rolling / static"],
    ["Trades", `${btK.trades} / ${btR.trades} / ${btS.trades}`, "Kalman / rolling / static"],
    ["Formation log L", f2(kf.llT.slice(0, nf).reduce((a, b) => a + b, 0), 1), `h&#770; = ${kf.h0.toExponential(2)}`],
  ].map(([k, v, s]) => `<div class="kpi"><div class="k">${k}</div><div class="v" style="font-size:16px">${v}</div><div class="s">${s}</div></div>`).join("");
  // hedge ratio
  const kb = Array.from(kf.betaFilt), ksd = Array.from(kf.betaSd);
  draw("labBeta", [
    ...band(idx, kb.map((b, i) => b - 2 * ksd[i]), kb.map((b, i) => b + 2 * ksd[i]), cK, "Kalman 95% band"),
    ln(idx, Array.from(sp.beta), ink, "truth", { line: { dash: "dash", width: 1.5, color: ink } }),
    ln(idx, Array.from(ro.beta), cR, "rolling OLS"), ln(idx, Array.from(bS), cS, "static OLS"),
    ln(idx, kb, cK, "Kalman"),
  ], { shapes: [vline(nf, mut)], yaxis: { range: niceRange([...sp.beta.slice(nf), ...kb.slice(nf), st.beta], 0.25) } });
  legend("lgBeta", [["truth", "--ink", true], ["Kalman (filtered, ±2 s.d.)", "--s1"], ["rolling OLS", "--s3"], ["static OLS", "--s2"]]);
  draw("labGain", [ln(idx, Array.from(kf.K2), cK, "K beta", { ht: "K: %{y:.4f}<extra></extra>" })], { yaxis: { type: "log" } });
  const i10 = idx.slice(10);
  draw("labVar", [ln(i10, Array.from(kf.p22Pred).slice(10), cK, "P(t|t-1)", { line: { dash: "dot", color: cK, width: 2 } }),
    ln(i10, Array.from(kf.p22Filt).slice(10), cK, "P(t|t)")], { yaxis: { type: "log" } });
  legend("lgVar", [["before update P(t|t-1)", "--s1", true], ["after update P(t|t)", "--s1"]]);
  const v = sl(kf.v), b2 = sl(kf.sd).map((s) => 2 * s);
  draw("labInnov", [...band(tr, b2.map((b) => -b), b2, cK, "band"), ln(tr, v, cK, "innovation", { line: { width: 1, color: cK } })]);
  draw("labZ", [ln(tr, sl(zK), cK, "Kalman z", { line: { width: 1, color: cK } }), ln(tr, sl(zR), cR, "rolling z", { line: { width: 1, color: cR } }),
    { type: "scatter", mode: "lines", x: tr, y: sl(pK).map((p) => p * 3.2), name: "Kalman position", line: { color: cssv("--ink-2"), width: 1, shape: "hv" },
      hovertemplate: "position: %{y}<extra></extra>" }],
  { shapes: [hline(entry, mut), hline(-entry, mut), hline(0, cssv("--axis"), "solid")], yaxis: { range: [-5, 5] } });
  legend("lgZ", [["Kalman z (innovation / √F)", "--s1"], ["rolling-OLS z", "--s3"], ["Kalman position (±1, scaled)", "--ink-2"]]);
  draw("labEq", [ln(tr, sl(btK.equity), cK, "Kalman"), ln(tr, sl(btR.equity), cR, "rolling OLS"), ln(tr, sl(btS.equity), cS, "static OLS")]);
  legend("lgEq", [["Kalman", "--s1"], ["rolling OLS", "--s3"], ["static OLS", "--s2"]]);
  labSurface(sp, nf, delta, rm);
}
let labSurf = null;
function labSurface(sp, nf, delta, rm) {
  const lds = Array.from({ length: 15 }, (_, i) => -7 + i * 0.5), lrs = Array.from({ length: 7 }, (_, i) => -1.5 + i * 0.5);
  const key = `${sp.scenario}|${$("#labSeed").value}`;
  if (!labSurf || labSurf.key !== key) {
    const z = K.likelihoodSurface(sp.y, sp.x, nf, lds.map((d) => 10 ** d), lrs.map((r) => 10 ** r));
    let best = [0, 0], bv = -Infinity;
    z.forEach((row, i) => row.forEach((v, j) => { if (v > bv) { bv = v; best = [i, j]; } }));
    labSurf = { key, z, best };
  }
  const { z, best } = labSurf;
  const zmax = Math.max(...z.flat());
  // the surface is very peaked (differences of hundreds of log points): colour by log10(1 + max - log L)
  const gap = z.map((r) => r.map((v) => Math.log10(1 + zmax - v)));
  const raw = z.map((r) => r.map((v) => v - zmax));
  draw("labLL", [{ type: "heatmap", x: lds, y: lrs, z: gap, customdata: raw, colorscale: seqScale(), reversescale: true, showscale: true,
    colorbar: { thickness: 8, len: 0.9, title: { text: "log10(1 + max − log L)", side: "right", font: { size: 10 } }, tickfont: { size: 9, color: cssv("--muted") } },
    hovertemplate: "log10 δ %{x}<br>log10 R× %{y}<br>log L − max %{customdata:.1f}<extra></extra>" },
  { type: "scatter", mode: "markers", x: [Math.log10(delta)], y: [Math.log10(rm)], marker: { symbol: "x", size: 11, color: cssv("--s2"), line: { width: 2 } }, hoverinfo: "skip" },
  { type: "scatter", mode: "markers", x: [lds[best[1]]], y: [lrs[best[0]]], marker: { symbol: "circle-open", size: 14, color: cssv("--ink"), line: { width: 2 } }, hoverinfo: "skip" }],
  { hovermode: "closest", margin: { l: 46, r: 40, t: 6, b: 36 }, xaxis: { title: { text: "log10 process noise δ", font: { size: 10.5 } } }, yaxis: { title: { text: "log10 measurement noise ×", font: { size: 10.5 } } } });
}
function labMle() {
  if (!labSurf) return;
  $("#labDelta").value = -7 + labSurf.best[1] * 0.5;
  $("#labRm").value = -1.5 + labSurf.best[0] * 0.5;
  labRun();
}
function niceRange(arr, pad) {
  const a = arr.filter(Number.isFinite);
  if (!a.length) return undefined;
  const lo = Math.min(...a), hi = Math.max(...a), p = Math.max(pad * (hi - lo), 0.05);
  return [lo - p, hi + p];
}

// ------------------------------------------------------------------------------------------------ pairs
async function pairsInit(force) {
  const idx = await getJSON("data/pairs/index.json");
  if (!drawn.pairTable || force) {
    $("#pairTable").innerHTML = `<table class="t"><thead><tr><th>Pair</th><th>Group</th><th>Since</th><th class="num">EG p (2y)</th>
      <th class="num">Kalman z</th><th class="num">OU half-life</th><th>Verdict (Kalman hedge)</th>
      ${FAM_ORDER.slice(0, 4).map((f) => `<th class="num">${esc(FAM[f].label)}</th>`).join("")}</tr></thead><tbody>
      ${idx.pairs.map((p) => `<tr class="click${p.id === DATA.pair ? " sel" : ""}" data-id="${esc(p.id)}" tabindex="0">
        <td><b>${esc(p.id)}</b></td><td>${esc(p.group)}</td><td>${esc((p.start || "").slice(0, 4))}</td>
        <td class="num">${f2(p.eg_p, 3)}</td><td class="num">${f2(p.z_now)}</td><td class="num">${f2(p.half_life, 0)}</td>
        <td>${p.kind === "basket" ? '<span class="badge ev">analysis only</span>' : (p.tradable ? '<span class="badge good">tradable</span>' : '<span class="badge bad">not tradable</span>')}</td>
        ${FAM_ORDER.slice(0, 4).map((f) => `<td class="num">${f2(p.sharpe[f])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    $("#pairTable").querySelectorAll("tr.click").forEach((tr) => {
      tr.addEventListener("click", () => showPair(tr.dataset.id));
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter") showPair(tr.dataset.id); });
    });
    drawn.pairTable = true;
  }
  const want = DATA.pair || (location.hash.startsWith("#pairs/") ? decodeURIComponent(location.hash.slice(7)) : idx.pairs[0].id);
  if (!drawn.pairView || force || drawn.pairView !== want) await showPair(want);
}
async function showPair(id) {
  const idx = await getJSON("data/pairs/index.json");
  const meta = idx.pairs.find((p) => p.id === id) || idx.pairs[0];
  DATA.pair = meta.id;
  document.querySelectorAll("#pairTable tr.click").forEach((tr) => tr.classList.toggle("sel", tr.dataset.id === meta.id));
  const d = await getJSON(`data/pairs/${meta.file}`);
  if (d.kind === "basket") return showBasket(d, meta);
  const g = d.kalman_grid;
  const view = $("#pairView");
  view.innerHTML = `
    <div class="panel"><h3>${esc(d.id)} <span class="note">${esc(d.group)} &middot; ${esc(d.start)} to ${esc(d.end)}</span></h3>
      ${d.note ? `<p>${esc(d.note)}</p>` : ""}
      <div class="controls">
        <label>Process noise &delta; <output id="pvD"></output><input type="range" id="pvDelta" min="0" max="${g.deltas.length - 1}" step="1" value="3"></label>
        <label>Measurement noise &times; <output id="pvR"></output><input type="range" id="pvRm" min="0" max="${g.rmult.length - 1}" step="1" value="1"></label>
        <label>Entry |z| <output id="pvE"></output><input type="range" id="pvEntry" min="1" max="3.5" step="0.25" value="2"></label>
      </div>
      <p class="note">Kalman hedge over the last three years for the chosen noise setting (precomputed grid; h&#770; from the two years before). Positions are recomputed here from z.</p>
    </div>
    <div class="grid g2" style="margin-top:12px">
      <div class="panel"><h2>Kalman hedge ratio &plusmn;2 s.d.</h2><div id="pvBeta" class="chart short"></div></div>
      <div class="panel"><h2>Standardised innovation z and positions</h2><div id="pvZ" class="chart short"></div></div>
      <div class="panel"><h2>Innovation with &plusmn;2&radic;F band</h2><div id="pvInnov" class="chart short"></div></div>
      <div class="panel"><h2>Hedge ratios since the start (weekly)</h2><div class="legend" id="lgHist"></div><div id="pvHist" class="chart short"></div></div>
      <div class="panel" style="grid-column:1 / -1"><h2>Walk-forward backtests (frozen configurations, net of costs)</h2><div class="legend" id="lgWf"></div><div id="pvWf" class="chart short"></div><div class="scroll" id="pvWfTable"></div></div>
      <div class="panel" style="grid-column:1 / -1"><h2>Statistical residual or tradable opportunity? (last date)</h2><div class="scroll" id="pvOpp"></div></div>
      <div class="panel"><h2>Residual diagnostics (Kalman hedge innovations)</h2><div id="pvAcf" class="chart short"></div><div id="pvDiag"></div></div>
      <div class="panel"><h2>Structural breaks: Page CUSUM on OU innovations</h2><div class="legend" id="lgPage"></div><div id="pvPage" class="chart short"></div></div>
      <div class="panel"><h2>Frozen formation spread with PELT change points</h2><div id="pvSpread" class="chart short"></div></div>
      <div class="panel"><h2>Rolling Engle-Granger p-value (252 days)</h2><div id="pvEg" class="chart short"></div></div>
    </div>`;
  const redraw = () => pairCharts(d);
  ["pvDelta", "pvRm", "pvEntry"].forEach((k) => $(`#${k}`).addEventListener("input", redraw));
  pairCharts(d);
  pairStatic(d);
  drawn.pairView = meta.id;
  try { history.replaceState(null, "", `#pairs/${encodeURIComponent(meta.id)}`); } catch (e) { /* */ }
  postHeight();
}
const plusSd = (a, sd, k) => a.map((v, i) => (v === null || sd[i] === null ? null : v + k * sd[i]));   // null-safe
function showBasket(d, meta) {
  const hs = Object.fromEntries(d.hedge_summary.map((h) => [h.hedge, h]));
  const kb = hs.basket_kalman, ss = hs.single_static, ct = d.common_trend, peers = d.peers;
  const PC = ["--s1", "--s2", "--s3", "--s4"];
  const LAB = { unhedged: "No hedge", etf_static: "Sector ETF (XLI), static", single_static: "CAT vs DE, static OLS",
    single_kalman: "CAT vs DE, Kalman", basket_static: "Basket, static OLS", basket_rolling: "Basket, 250-day rolling OLS",
    basket_kalman: "Basket, Kalman" };
  const nW = d.hedge_windows.length;
  $("#pairView").innerHTML = `
    <div class="panel"><h3>${esc(d.id)} <span class="note">${esc(d.group)} &middot; ${esc(d.start)} to ${esc(d.end)}</span></h3><p>${esc(d.note)}</p>
      <div class="kpis">
        <div class="kpi"><div class="k">Kalman basket hedge</div><div class="v">${f2(kb.median_var_ratio_vs_single_static)}&times;</div><div class="s">hedged variance vs CAT/DE static; better in ${pc(kb.share_better_than_single_static, 0)} of ${nW} windows</div></div>
        <div class="kpi"><div class="k">Daily hedged volatility</div><div class="v">${f2(kb.median_daily_vol_bp, 0)} bp</div><div class="s">vs ${f2(ss.median_daily_vol_bp, 0)} bp hedged with DE, ${f2(hs.unhedged.median_daily_vol_bp, 0)} bp unhedged</div></div>
        <div class="kpi"><div class="k">Engle-Granger p &lt; 5%</div><div class="v">${pc(d.eg.share_p_below_5pct_basket, 0)}</div><div class="s">of formation windows (basket); ${pc(d.eg.share_p_below_5pct_single, 0)} for CAT/DE</div></div>
        <div class="kpi"><div class="k">CAT vs the common trend</div><div class="v">${f2(ct.assets[0].z_now)}</div><div class="s">deviation z; half-life ${f2(ct.assets[0].half_life, 0)} days</div></div>
      </div></div>
    <div class="grid g2" style="margin-top:12px">
      <div class="panel"><h2>Kalman basket weights (weekly, &plusmn;2 s.d.)</h2><div class="legend" id="lgBw"></div><div id="bkW" class="chart"></div></div>
      <div class="panel"><h2>Hedge quality over ${nW} walk-forward windows</h2><div id="bkHq" class="chart"></div>
        <p class="note">Median variance of next-day hedged returns relative to the static CAT/DE hedge (below 1 = better). Formation 504 days, hedge applied over the next 126, weights known the day before.</p></div>
      <div class="panel"><h2>Basket innovation z (last three years)</h2><div id="bkZ" class="chart short"></div><p class="note">Standardised one-step surprise of the Kalman basket regression; shown as a signal, not traded.</p></div>
      <div class="panel"><h2>Deviations from the shared industrial trend (last year)</h2><div class="legend" id="lgCt"></div><div id="bkCt" class="chart short"></div></div>
      <div class="panel" style="grid-column:1 / -1"><h2>Common-trend model, vector observations (fitted ${esc(ct.fit_window[0])} to ${esc(ct.fit_window[1])}, then filtered forward)</h2>
        <div class="scroll"><table class="t"><thead><tr><th>Stock</th><th class="num">Loading on the trend</th><th class="num">AR(1) &phi;</th><th class="num">Half-life (days)</th><th class="num">Deviation s.d.</th><th class="num">z now</th></tr></thead><tbody>
        ${ct.assets.map((a) => `<tr><td>${esc(a.ticker)}</td><td class="num">${f2(a.loading, 3)}</td><td class="num">${f2(a.phi, 4)}</td><td class="num">${f2(a.half_life, 0)}</td><td class="num">${pc(a.sd_deviation, 1)}</td><td class="num">${f2(a.z_now)}</td></tr>`).join("")}</tbody></table></div>
        <p class="note">y<sub>i,t</sub> = &mu;<sub>i</sub> + &lambda;<sub>i</sub>&tau;<sub>t</sub> + m<sub>i,t</sub>: one random-walk trend shared by the five stocks (CAT's loading fixed at 1) and an AR(1) deviation per stock, estimated jointly by maximum likelihood from the filter's exact likelihood.</p></div>
    </div>`;
  const kw = d.kalman_weights, x = kw.dates, tr = [];
  peers.forEach((p, i) => {
    const c = cssv(PC[i]);
    tr.push(...band(x, plusSd(kw.w[p], kw.w_sd[p], -2), plusSd(kw.w[p], kw.w_sd[p], 2), c, p));
    tr.push(ln(x, kw.w[p], c, p));
  });
  draw("bkW", tr, { shapes: [hline(0, cssv("--axis"), "solid")] });
  legend("lgBw", peers.map((p, i) => [p, PC[i]]));
  const order = ["unhedged", "etf_static", "single_static", "single_kalman", "basket_static", "basket_rolling", "basket_kalman"];
  draw("bkHq", [{ type: "bar", orientation: "h", y: order.map((k) => LAB[k]), x: order.map((k) => hs[k].median_var_ratio_vs_single_static),
    marker: { color: order.map((k) => cssv(k.startsWith("basket") ? "--s1" : k.startsWith("single") ? "--s2" : k === "etf_static" ? "--s3" : "--muted")) },
    hovertemplate: "%{y}: %{x:.3f}<extra></extra>" }], { hovermode: "closest", margin: { l: 170, r: 10, t: 6, b: 28 }, shapes: [vline(1, cssv("--axis"), "solid")] });
  const sp = d.kalman_spread;
  draw("bkZ", [ln(sp.dates, sp.z, cssv("--s1"), "z", { line: { width: 1, color: cssv("--s1") } })],
    { shapes: [hline(2, cssv("--muted")), hline(-2, cssv("--muted"))], yaxis: { range: [-6, 6] } });
  const CC = { CAT: "--ink", DE: "--s1", CMI: "--s2", PCAR: "--s3", URI: "--s4" };
  draw("bkCt", Object.keys(ct.z).map((c) => ln(ct.dates, ct.z[c], cssv(CC[c] || "--muted"), c)),
    { shapes: [hline(2, cssv("--muted")), hline(-2, cssv("--muted"))] });
  legend("lgCt", Object.keys(ct.z).map((c) => [c, CC[c] || "--muted"]));
  drawn.pairView = meta.id;
  try { history.replaceState(null, "", `#pairs/${encodeURIComponent(meta.id)}`); } catch (e) { /* */ }
  postHeight();
}
function pairCharts(d) {
  const g = d.kalman_grid;
  const di = +$("#pvDelta").value, ri = +$("#pvRm").value, entry = +$("#pvEntry").value;
  const delta = g.deltas[di], rm = g.rmult[ri];
  $("#pvD").textContent = delta.toExponential(0);
  $("#pvR").textContent = String(rm);
  $("#pvE").textContent = entry.toFixed(2);
  const key = `${fmtG(delta)}|${fmtG(rm)}`;
  const s = g.grid[key];
  if (!s) return;
  const x = g.dates, cK = cssv("--s1"), mut = cssv("--muted");
  draw("pvBeta", [...band(x, s.beta.map((b, i) => b - 2 * s.beta_sd[i]), s.beta.map((b, i) => b + 2 * s.beta_sd[i]), cK, "band"),
    ln(x, s.beta, cK, "beta")]);
  const pos = K.positions(s.z.map((v) => (v === null ? NaN : v)), entry, 0.5, 4);
  draw("pvZ", [ln(x, s.z, cK, "z", { line: { width: 1, color: cK } }),
    { type: "scatter", mode: "lines", x, y: Array.from(pos, (p) => p * 3.2), line: { color: cssv("--ink-2"), width: 1, shape: "hv" }, name: "position", hovertemplate: "position %{y}<extra></extra>" }],
  { shapes: [hline(entry, mut), hline(-entry, mut)], yaxis: { range: [-6, 6] } });
  const innov = s.z.map((z, i) => (z === null || s.band[i] === null ? null : (z * s.band[i]) / 2));
  draw("pvInnov", [...band(x, s.band.map((b) => (b === null ? null : -b)), s.band, cK, "band"), ln(x, innov, cK, "innovation", { line: { width: 1, color: cK } })]);
}
function fmtG(v) { // match Python's format(v, "g") for the grid keys
  if (v >= 1e-4 && v < 1e6) return String(+v.toPrecision(6));
  const e = v.toExponential().replace("e-", "e-0").replace(/e-0(\d\d)/, "e-$1");
  return e.replace(/\.?0+e/, "e");
}
function pairStatic(d) {
  const h = d.history, items = [];
  const traces = [];
  for (const f of ["kalman_hedge", "kalman_spread", "rolling", "static"]) {
    if (!h[f]) continue;
    traces.push(ln(h.dates, h[f].beta, cssv(FAM[f].c), `${FAM[f].label} (${h[f].spec})`));
    items.push([`${FAM[f].label} (${h[f].spec})`, FAM[f].c]);
  }
  draw("pvHist", traces);
  legend("lgHist", items);
  const wf = d.walk_forward.families, wtr = [], wit = [];
  for (const f of FAM_ORDER) {
    const v = wf[f];
    if (!v || !v.equity_weekly) continue;
    wtr.push(ln(v.equity_weekly.dates, v.equity_weekly.equity, cssv(FAM[f].c), FAM[f].label));
    wit.push([`${FAM[f].label} (${v.spec}/${v.rule})`, FAM[f].c]);
  }
  draw("pvWf", wtr);
  legend("lgWf", wit);
  $("#pvWfTable").innerHTML = `<table class="t"><thead><tr><th>Family</th><th>Config</th><th class="num">Net Sharpe</th><th class="num">Gross Sharpe</th><th class="num">Ann. return</th><th class="num">Max DD</th><th class="num">Trades</th><th class="num">Win rate</th></tr></thead><tbody>
    ${FAM_ORDER.filter((f) => wf[f]).map((f) => { const v = wf[f]; return `<tr><td>${esc(FAM[f].label)}</td><td>${esc(v.spec)} / ${esc(v.rule)}</td>
      <td class="num">${f2(v.net.sharpe)}</td><td class="num">${f2(v.gross.sharpe)}</td><td class="num">${pc(v.net.ann_return)}</td>
      <td class="num">${pc(v.net.max_drawdown)}</td><td class="num">${v.net.n_trades}</td><td class="num">${pc(v.net.win_rate, 0)}</td></tr>`; }).join("")}</tbody></table>`;
  const op = d.opportunity;
  $("#pvOpp").innerHTML = `<table class="t"><thead><tr><th>Model</th><th class="num">Hedge &beta;</th><th class="num">z signal</th><th class="num">OU z</th><th class="num">Half-life</th>
    <th class="num">P(converge, 60d)</th><th class="num">E[days]</th><th class="num">E[gross]</th><th class="num">Costs</th><th class="num">Borrow</th><th class="num">E[net]</th><th>Verdict</th></tr></thead><tbody>
    ${["kalman_hedge", "kalman_spread", "rolling", "static"].filter((f) => op[f]).map((f) => { const o = op[f]; return `<tr><td>${esc(FAM[f].label)}</td>
      <td class="num">${f2(o.beta, 3)}</td><td class="num">${f2(o.z_signal)}</td><td class="num">${f2(o.z_ou)}</td><td class="num">${f2(o.half_life, 0)}</td>
      <td class="num">${pc(o.p_converge, 0)}</td><td class="num">${f2(o.expected_days, 0)}</td><td class="num">${pc(o.expected_gross, 2)}</td>
      <td class="num">${pc(o.cost_roundtrip, 2)}</td><td class="num">${pc(o.borrow_cost, 3)}</td><td class="num">${pc(o.expected_net, 2)}</td>
      <td>${o.tradable ? '<span class="badge good">tradable</span>' : '<span class="badge bad">no</span>'}</td></tr>
      ${(o.reasons.length || o.warnings.length) ? `<tr><td></td><td colspan="11"><ul class="reasons">${o.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}${o.warnings.map((r) => `<li>warning: ${esc(r)}</li>`).join("")}</ul></td></tr>` : ""}`; }).join("")}</tbody></table>
    <p class="note">Assumptions: the frozen-hedge spread is an Ornstein-Uhlenbeck process with the parameters fitted on the last 252 days; daily monitoring; exit at |z| = 0.5, stop at 4, time stop 60 days; costs from the cost model; borrow 0.25%/yr (general collateral, assumed available). A structural-break alarm in the last 21 days vetoes the trade.</p>`;
  const dg = op.kalman_hedge.diagnostics, cK = cssv("--s1");
  draw("pvAcf", [{ type: "bar", x: dg.acf.map((_, i) => i).slice(1), y: dg.acf.slice(1), marker: { color: cK }, hovertemplate: "lag %{x}: %{y:.3f}<extra></extra>" }],
    { shapes: [hline(1.96 / Math.sqrt(dg.n), cssv("--muted")), hline(-1.96 / Math.sqrt(dg.n), cssv("--muted"))], hovermode: "closest", xaxis: { title: { text: "lag (days)", font: { size: 10.5 } } } });
  $("#pvDiag").innerHTML = `<table class="t"><tbody><tr><td>mean / variance of z</td><td class="num">${f2(dg.mean, 3)} / ${f2(dg.variance, 3)}</td><td class="note">a correct model gives 0 / 1</td></tr>
    <tr><td>Ljung-Box (10 lags) p</td><td class="num">${f2(dg.ljung_box_p, 3)}</td><td class="note">autocorrelation left in the innovations</td></tr>
    <tr><td>Jarque-Bera p</td><td class="num">${f2(dg.jarque_bera_p, 3)}</td><td class="note">normality</td></tr>
    <tr><td>ARCH-LM (5) p</td><td class="num">${f2(dg.arch_p, 3)}</td><td class="note">volatility clustering</td></tr>
    <tr><td>PIT Kolmogorov-Smirnov p</td><td class="num">${f2(dg.pit_ks_p, 3)}</td><td class="note">calibration of the predictive distribution</td></tr></tbody></table>`;
  const b = d.breaks, mut = cssv("--muted");
  draw("pvPage", [ln(b.dates, b.page_pos, cssv("--s1"), "S+ (spread rising)"), ln(b.dates, b.page_neg, cssv("--s2"), "S- (spread falling)")],
    { shapes: [hline(b.page_h, cssv("--critical"), "dash"), ...b.page_alarms.map((a) => vline(a, cssv("--critical")))] });
  legend("lgPage", [["S+ (spread above its OU path)", "--s1"], ["S- (below)", "--s2"], [`alarm threshold h = ${b.page_h}`, "--critical", true]]);
  draw("pvSpread", [ln(b.dates, b.frozen_spread, cssv("--s2"), "frozen spread")], { shapes: b.pelt.map((c) => vline(c, mut, "dash")) });
  draw("pvEg", [ln(b.dates, b.rolling_eg_p, cssv("--s3"), "EG p-value")], { shapes: [hline(0.05, mut), hline(0.2, mut, "dash")], yaxis: { range: [0, 1] } });
}

// ------------------------------------------------------------------------------------------------ study
async function renderStudy(force) {
  if (drawn.study && !force) return;
  const o = await getJSON("data/overview.json");
  const s = $("#tab-study");
  const fams = FAM_ORDER.filter((f) => o.test_summary[f]);
  s.innerHTML = `
    <p class="lead">CRSP point-in-time S&amp;P 500 members in semiconductor, technology and industrial industries; formation 504 days, trading 126 days, 20 pairs per window, signal at the close, fill at the next open, quote-based half-spreads, impact, commission and borrow. Development 1995-2004, validation 2005-2012, test 2013-2024.</p>
    <div class="panel"><h2>Test split, frozen configurations (net of costs)</h2><div class="scroll"><table class="t"><thead><tr><th>Family</th><th>Config</th><th class="num">Sharpe &plusmn; s.e.</th><th class="num">Ann. return</th><th class="num">Vol</th><th class="num">Max DD</th><th class="num">Trades</th><th class="num">Win</th><th class="num">Median hold</th><th class="num">Costs bp/yr</th><th class="num">Borrow bp/yr</th><th class="num">Turnover/yr</th></tr></thead><tbody>
      ${fams.map((f) => { const v = o.test_summary[f]; return `<tr><td>${esc(FAM[f].label)}</td><td>${esc(o.frozen[f].spec)} / ${esc(o.frozen[f].rule)}</td>
        <td class="num">${f2(v.sharpe)} &plusmn; ${f2(v.sharpe_se)}</td><td class="num">${pc(v.ann_return, 2)}</td><td class="num">${pc(v.ann_vol, 1)}</td><td class="num">${pc(v.max_drawdown, 1)}</td>
        <td class="num">${v.n_trades}</td><td class="num">${pc(v.win_rate, 0)}</td><td class="num">${f2(v.median_holding_days, 0)}</td><td class="num">${f2(v.cost_total_bps_yr, 0)}</td>
        <td class="num">${f2(v.borrow_bps_yr, 1)}</td><td class="num">${f2(v.turnover_yr, 1)}</td></tr>`; }).join("")}</tbody></table></div></div>
    <div class="grid g2" style="margin-top:12px">
      <div class="panel"><h2>Validation Sharpe by model and rule (2005-2012)</h2><div id="stVal" class="chart tall"></div><p class="note">The best cell of each family was frozen. ${esc(o.validation.note || "")}</p></div>
      <div class="panel"><h2>Process-noise sensitivity on the test split (exploratory)</h2><div class="legend" id="lgDelta"></div><div id="stDelta" class="chart tall"></div><p class="note">${esc(o.mle_note)}</p></div>
      <div class="panel"><h2>Cost sensitivity (test, exploratory)</h2><div class="legend" id="lgCost"></div><div id="stCost" class="chart"></div></div>
      <div class="panel"><h2>Hedge quality: one-step hedged-return variance vs ROLL250</h2><div id="stHq" class="chart"></div><p class="note">Bars: median variance ratio over 480 test pair-windows (below 1 = better hedge). Kalman hedges hedge better; they do not trade better.</p></div>
    </div>
    <div class="panel" style="margin-top:12px"><h2>Other exploratory checks (test split)</h2><div class="scroll" id="stOther"></div></div>
    <h3 style="margin:18px 0 6px">Synthetic experiments (known truth)</h3>
    <div class="grid g2">
      <div class="panel"><h2>Hedge-ratio tracking RMSE (mean of 30 seeds)</h2><div id="stSyn1" class="chart tall"></div></div>
      <div class="panel"><h2>Net Sharpe by data-generating process</h2><div id="stSyn3" class="chart tall"></div></div>
      <div class="panel" style="grid-column:1 / -1"><h2>Break detection at a matched 20% false-alarm rate (200 seeds per scenario)</h2><div class="scroll" id="stSyn2"></div>
        <p class="note">Thresholds calibrated on separate stable-pair simulations; break 100 days into a 252-day monitoring window. The textbook CUSUM and PELT rows use their usual bounds and are badly over-sized on persistent spreads.</p></div>
      <div class="panel" style="grid-column:1 / -1"><h2>Adapt or follow? Trading after the break (mean per pair)</h2><div class="scroll" id="stSyn4"></div></div>
    </div>`;
  // validation heatmap
  const v = o.validation;
  const specs = v.specs, rules = ["fixed", "vol", "adaptive"];
  const z = specs.map((sp) => rules.map((r) => v.val[sp]?.[r] ?? null));
  draw("stVal", [{ type: "heatmap", x: rules, y: specs, z, colorscale: divScale(), zmid: 0, showscale: false, xgap: 2, ygap: 2,
    text: z.map((r) => r.map((x) => (x === null ? "" : x.toFixed(2)))), texttemplate: "%{text}", textfont: { size: 10.5, color: cssv("--ink") },
    hovertemplate: "%{y} / %{x}: %{z:.2f}<extra></extra>" }], { hovermode: "closest", margin: { l: 100, r: 8, t: 6, b: 28 } });
  // delta curve
  const dc = o.delta_curve;
  draw("stDelta", [ln(dc.deltas, dc.net, cssv("--s1"), "net", { mode: "lines+markers", marker: { size: 8 } }),
    ln(dc.deltas, dc.gross, cssv("--s1"), "gross", { mode: "lines+markers", line: { dash: "dot", color: cssv("--s1"), width: 2 }, marker: { size: 8 } }),
    { type: "scatter", mode: "markers", x: [dc.mle_x], y: [dc.mle_net], marker: { size: 11, color: cssv("--s2"), symbol: "diamond" }, name: "MLE (net)", hovertemplate: "MLE net %{y:.2f}<extra></extra>" }],
  { xaxis: { type: "log", title: { text: "δ = q / h", font: { size: 10.5 } } }, yaxis: { title: { text: "Sharpe", font: { size: 10.5 } } }, shapes: [hline(0, cssv("--axis"), "solid")] });
  legend("lgDelta", [["net Sharpe", "--s1"], ["gross Sharpe", "--s1", true], ["maximum likelihood (net, plotted at its median δ)", "--s2"]]);
  const cm = o.cost_curve;
  draw("stCost", fams.filter((f) => cm[f]).map((f) => ln(cm.mult, cm[f], cssv(FAM[f].c), FAM[f].label, { mode: "lines+markers", marker: { size: 7 } })),
    { xaxis: { title: { text: "cost multiplier (1 = base)", font: { size: 10.5 } } }, shapes: [hline(0, cssv("--axis"), "solid")] });
  legend("lgCost", fams.filter((f) => cm[f]).map((f) => [FAM[f].label, FAM[f].c]));
  const hq = o.hedge_quality;
  draw("stHq", [{ type: "bar", x: hq.map((r) => r.model), y: hq.map((r) => r.median_var_ratio), marker: { color: hq.map((r) => cssv(r.model.startsWith("ROLL") ? "--s3" : r.model === "STATIC" ? "--s2" : r.model === "KF-SPREAD" ? "--s4" : "--s1")) },
    customdata: hq.map((r) => [r.share_a_better, r.t_log_ratio]), hovertemplate: "%{x}: ratio %{y:.3f}<br>better in %{customdata[0]:.0%} of windows, t %{customdata[1]:.1f}<extra></extra>" }],
  { hovermode: "closest", yaxis: { range: [0.85, 1.15] }, shapes: [hline(1, cssv("--axis"), "solid")] });
  $("#stOther").innerHTML = `<table class="t"><thead><tr><th>Check</th><th>Family</th><th>Variant</th><th class="num">Net Sharpe</th><th class="num">Trades</th></tr></thead><tbody>
    ${o.other.map((r) => `<tr><td>${esc(r.check)}</td><td>${esc(FAM[r.family]?.label || r.family)}</td><td>${esc(r.variant)}</td><td class="num">${f2(r.sharpe)}</td><td class="num">${r.n_trades}</td></tr>`).join("")}</tbody></table>`;
  // synthetic
  const sy = o.synthetic;
  const heat = (id, mat, scale, zmid, fmt) => draw(id, [{ type: "heatmap", x: sy.dgps, y: sy.specs, z: mat, colorscale: scale, zmid, showscale: false, xgap: 2, ygap: 2,
    text: mat.map((r) => r.map((x) => (x === null ? "" : fmt(x)))), texttemplate: "%{text}", textfont: { size: 10, color: cssv("--ink") },
    hovertemplate: "%{y} on %{x}: %{text}<extra></extra>" }], { hovermode: "closest", margin: { l: 90, r: 8, t: 6, b: 70 }, xaxis: { tickangle: -30 } });
  heat("stSyn1", sy.rmse.map((r) => r.map((x) => (x === null ? null : Math.log10(x)))).map((r, i) => r), seqScale(), undefined, (x) => (10 ** x).toFixed(3));
  heat("stSyn3", sy.sharpe, divScale(), 0, (x) => x.toFixed(2));
  $("#stSyn2").innerHTML = `<table class="t"><thead><tr><th>Scenario</th><th>Monitor</th><th class="num">False alarms (stable, 252d)</th><th class="num">False alarms before break</th><th class="num">Detected within 126d</th><th class="num">Median delay (days)</th></tr></thead><tbody>
    ${sy.detection.map((r) => `<tr><td>${esc(r.scenario)}</td><td>${esc(r.monitor)}</td><td class="num">${pc(r.false_alarm_252d, 0)}</td><td class="num">${pc(r.false_alarm_pre_break, 0)}</td><td class="num">${pc(r.detect_within_126d, 0)}</td><td class="num">${f2(r.median_delay, 0)}</td></tr>`).join("")}</tbody></table>`;
  $("#stSyn4").innerHTML = `<table class="t"><thead><tr><th>Scenario</th><th>Model</th><th class="num">Trades before</th><th class="num">Trades after</th><th class="num">P&amp;L after the break (sum per pair, on gross)</th></tr></thead><tbody>
    ${sy.post_break.map((r) => `<tr><td>${esc(r.scenario)}</td><td>${esc(r.spec)}</td><td class="num">${f2(r.n_trades_pre_break, 1)}</td><td class="num">${f2(r.n_trades_post_break, 1)}</td><td class="num">${pc(r.pnl_post_break_on_gross, 1)}</td></tr>`).join("")}</tbody></table>`;
  drawn.study = true;
}

// ------------------------------------------------------------------------------------------------ data
async function renderData(force) {
  if (drawn.data && !force) return;
  const o = await getJSON("data/overview.json");
  const dl = await getJSON("data/downloads/index.json");
  $("#tab-data").innerHTML = `
    <div class="grid g3">${o.provenance.map((p) => `<div class="panel"><h2>${esc(p.name)}</h2><p>${esc(p.what)}</p><p class="note">${esc(p.licence)}</p><p class="note">digest ${esc(p.digest || "n/a")}</p></div>`).join("")}</div>
    <div class="panel" style="margin-top:12px"><h2>Downloads (standard JSON / CSV, schema kpt.experiment/1)</h2>
      <div class="scroll"><table class="t"><thead><tr><th>Experiment</th><th>Evidence</th><th>Files</th></tr></thead><tbody>
      ${dl.experiments.map((e) => `<tr><td>${esc(e.name)}<div class="note">${esc(e.experiment_id)}</div></td><td><span class="badge ev">${esc(e.evidence)}</span></td>
        <td>${e.files.map((f) => `<a href="data/downloads/${encodeURIComponent(f)}" download>${esc(f.split(".").pop().toUpperCase())}</a>`).join(" &middot; ")}</td></tr>`).join("")}
      ${dl.tables.map((t) => `<tr><td>${esc(t)}</td><td><span class="badge ev">table</span></td><td><a href="data/downloads/tables/${encodeURIComponent(t)}" download>${esc(t.split(".").pop().toUpperCase())}</a></td></tr>`).join("")}</tbody></table></div>
      <p class="note">Generated ${esc(o.generated_at)} &middot; package ${esc(o.package_version)} &middot; pre-registration ${esc(o.prereg_sha256.slice(0, 12))}. API and schemas: see the repository's docs/API.md and docs/SCHEMAS.md.</p></div>`;
  drawn.data = true;
}

function renderMath() {
  if (drawn.math || typeof renderMathInElement === "undefined") return;
  renderMathInElement($("#tab-math"), { delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\(", right: "\\)", display: false }], throwOnError: false });
  drawn.math = true;
}

// ------------------------------------------------------------------------------------------------ boot
function boot() {
  document.querySelectorAll("nav.tabs button").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
  $("#themeBtn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const nxt = cur === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", nxt); } catch (e) { /* */ }
    applyTheme(nxt);
  });
  window.addEventListener("storage", (e) => { if (e.key === "theme") applyTheme(e.newValue); });
  window.addEventListener("hashchange", () => {
    const h = location.hash.replace("#", "");
    const t = ["overview", "lab", "pairs", "study", "math", "data"].find((x) => h === x || h.startsWith(x + "/"));
    if (h.startsWith("pairs/")) DATA.pair = decodeURIComponent(h.slice(6));
    if (t && (t !== current || t === "pairs")) setTab(t);
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme(document.documentElement.getAttribute("data-theme")));
  ["labScen", "labSeed", "labDelta", "labRm", "labWin", "labEntry", "labCost"].forEach((k) => $(`#${k}`).addEventListener("input", labSchedule));
  $("#labMle").addEventListener("click", labMle);
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(() => postHeight()).observe(document.querySelector(".app"));
  const h = location.hash.replace("#", "");
  const start = ["overview", "lab", "pairs", "study", "math", "data"].find((t) => h === t || h.startsWith(t + "/")) || "overview";
  if (h.startsWith("pairs/")) DATA.pair = decodeURIComponent(h.slice(6));
  setTab(start);
}
boot();
