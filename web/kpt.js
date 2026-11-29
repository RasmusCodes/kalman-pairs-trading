// kpt.js - browser port of the lab's core numerics (Kalman hedge filter, rolling/static OLS, synthetic pairs,
// a next-day-execution backtest). Same algebra as src/kpt/ssm/fast.py; web/test/parity.json (generated from
// Python by scripts/make_parity.py) checks the port to ~1e-9.
// ES module, no dependencies.

const LOG2PI = Math.log(2 * Math.PI);

// ---------------------------------------------------------------- random numbers (seeded, reproducible)
export function rng(seed) {
  let a = (seed >>> 0) || 1;
  const next = () => {           // mulberry32
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  next.normal = () => {          // Box-Muller
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u = 0, v = 0;
    while (u === 0) u = next();
    v = next();
    const r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  };
  return next;
}

// ---------------------------------------------------------------- synthetic pairs (log prices, known truth)
export function makePair(scenario = "rw_beta", n = 1000, seed = 1, o = {}) {
  const p = Object.assign({ beta0: 1.0, x0: 4.0, sigmaX: 0.015, driftX: 0.0002, phi: 0.95, sigmaS: 0.006,
    qBeta: 0.002, betaJump: 0.3, tBreak: Math.floor(n / 2), sigmaRw: 0.002 }, o);
  const R = rng(seed);
  const x = new Float64Array(n), beta = new Float64Array(n), alpha = new Float64Array(n), s = new Float64Array(n);
  const y = new Float64Array(n);
  let xv = p.x0, m = 0, rw = 0, b = p.beta0, lvl = 0;
  for (let t = 0; t < n; t++) {
    xv += p.driftX + p.sigmaX * R.normal();
    x[t] = xv;
    m = t === 0 ? 0 : p.phi * m + p.sigmaS * R.normal();
    let sp = m, a = 0;
    if (scenario === "rw_beta" && t > 0) b += p.qBeta * R.normal();
    if (scenario === "break" && t >= p.tBreak) { b = p.beta0 + p.betaJump; a = -p.betaJump * x[p.tBreak]; }
    if (scenario === "breakdown" && t >= p.tBreak) { rw += p.sigmaS * R.normal(); sp = s[p.tBreak - 1] + rw; }
    if (scenario === "partial" && t > 0) { lvl += p.sigmaRw * R.normal(); sp = m + lvl; }
    if (scenario === "sine") b = p.beta0 + 0.3 * Math.sin(2 * Math.PI * t / Math.max(n / 2, 1));
    beta[t] = b; alpha[t] = a; s[t] = sp;
    y[t] = a + b * xv + sp;
  }
  return { scenario, y, x, beta, alpha, spread: s, breakIndex: ["break", "breakdown"].includes(scenario) ? p.tBreak : null };
}

// ---------------------------------------------------------------- OLS helpers
export function simpleOLS(y, x, lo = 0, hi = y.length) {
  let n = 0, sx = 0, sy = 0;
  for (let i = lo; i < hi; i++) { if (Number.isFinite(y[i]) && Number.isFinite(x[i])) { n++; sx += x[i]; sy += y[i]; } }
  const mx = sx / n, my = sy / n;
  let sxx = 0, sxy = 0, syy = 0;
  for (let i = lo; i < hi; i++) {
    if (!(Number.isFinite(y[i]) && Number.isFinite(x[i]))) continue;
    const dx = x[i] - mx, dy = y[i] - my;
    sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
  }
  const beta = sxy / sxx, alpha = my - beta * mx;
  const ssr = Math.max(syy - beta * sxy, 0);
  return { alpha, beta, residSd: Math.sqrt(ssr / (n - 2)), n, betaSe: Math.sqrt(ssr / (n - 2) / sxx) };
}

// rolling OLS over windows ENDING at t; oos=true shifts by one day (window ends at t-1)
export function rollingOLS(y, x, window, oos = true) {
  const n = y.length;
  const a = new Float64Array(n).fill(NaN), b = new Float64Array(n).fill(NaN), sd = new Float64Array(n).fill(NaN);
  for (let t = window - 1; t < n; t++) {
    const r = simpleOLS(y, x, t - window + 1, t + 1);
    const k = oos ? t + 1 : t;
    if (k < n) { a[k] = r.alpha; b[k] = r.beta; sd[k] = r.residSd; }
  }
  return { alpha: a, beta: b, residSd: sd };
}

// ---------------------------------------------------------------- the 2-state Kalman hedge filter
// y_t = alpha_t + beta_t xc_t + eps,  (alpha, beta) random walks; xc = x - center
export function dynregFilter(y, xc, qa, qb, h, { a0 = 0, b0 = 1, P0 = [1e6, 0, 1e6], burn = 2, qab = 0 } = {}) {
  const n = y.length;
  const out = {
    alphaPred: new Float64Array(n), betaPred: new Float64Array(n), alphaFilt: new Float64Array(n),
    betaFilt: new Float64Array(n), p11Pred: new Float64Array(n), p22Pred: new Float64Array(n),
    p11Filt: new Float64Array(n), p22Filt: new Float64Array(n), v: new Float64Array(n).fill(NaN),
    F: new Float64Array(n).fill(NaN), K1: new Float64Array(n), K2: new Float64Array(n), llT: new Float64Array(n),
  };
  let a = a0, b = b0, p11 = P0[0], p12 = P0[1], p22 = P0[2];
  for (let t = 0; t < n; t++) {
    const yt = y[t], xt = xc[t];
    out.alphaPred[t] = a; out.betaPred[t] = b; out.p11Pred[t] = p11; out.p22Pred[t] = p22;
    let f11 = p11, f12 = p12, f22 = p22;
    if (Number.isFinite(yt) && Number.isFinite(xt)) {
      const g1 = p11 + p12 * xt, g2 = p12 + p22 * xt;
      const F = g1 + g2 * xt + h;
      const K1 = g1 / F, K2 = g2 / F;
      const v = yt - a - b * xt;
      a += K1 * v; b += K2 * v;
      const A11 = 1 - K1, A12 = -K1 * xt, A21 = -K2, A22 = 1 - K2 * xt;   // Joseph form
      const M11 = A11 * p11 + A12 * p12, M12 = A11 * p12 + A12 * p22;
      const M21 = A21 * p11 + A22 * p12, M22 = A21 * p12 + A22 * p22;
      f11 = M11 * A11 + M12 * A12 + h * K1 * K1;
      f12 = M11 * A21 + M12 * A22 + h * K1 * K2;
      f22 = M21 * A21 + M22 * A22 + h * K2 * K2;
      out.v[t] = v; out.F[t] = F; out.K1[t] = K1; out.K2[t] = K2;
      out.llT[t] = t >= burn ? -0.5 * (LOG2PI + Math.log(F) + v * v / F) : 0;
    }
    out.alphaFilt[t] = a; out.betaFilt[t] = b; out.p11Filt[t] = f11; out.p22Filt[t] = f22;
    p11 = f11 + qa; p12 = f12 + qab; p22 = f22 + qb;
  }
  out.loglik = out.llT.reduce((s, v) => s + v, 0);
  return out;
}

// convenience: Kalman hedge with signal-to-noise delta relative to the formation residual variance
export function kalmanHedge(y, x, nForm, delta, rmult = 1) {
  const o = simpleOLS(y, x, 0, nForm);
  const h0 = o.residSd * o.residSd;
  const c = x[0];
  const xc = Array.from(x, v => v - c);
  const f = dynregFilter(y, xc, delta * h0, delta * h0, rmult * h0, { a0: y[0], b0: 1, burn: 2 });
  const n = y.length;
  const z = new Float64Array(n), sd = new Float64Array(n), alpha = new Float64Array(n), betaSd = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    sd[t] = Math.sqrt(f.F[t]); z[t] = f.v[t] / sd[t]; alpha[t] = f.alphaFilt[t] - f.betaFilt[t] * c;
    betaSd[t] = Math.sqrt(f.p22Filt[t]);
  }
  return { ...f, z, sd, alpha, betaSd, h0 };
}

// ---------------------------------------------------------------- trading
export function positions(z, entry = 2, exit = 0.5, stop = 4) {
  const n = z.length, pos = new Int8Array(n);
  let cur = 0;
  for (let i = 0; i < n; i++) {
    const v = z[i];
    if (Number.isFinite(v)) {
      if (cur === 0) { if (v >= entry && v < stop) cur = -1; else if (v <= -entry && v > -stop) cur = 1; }
      else if (cur === -1 && (v <= exit || v >= stop)) cur = 0;
      else if (cur === 1 && (v >= -exit || v <= -stop)) cur = 0;
    }
    pos[i] = cur;
  }
  return pos;
}

// Next-day execution: a position decided at the close of t earns from t+1 to t+2, on the hedge frozen at entry.
// Returns daily returns on gross exposure, net of a per-side cost (bps of traded notional).
export function backtest(y, x, pos, beta, start, costBps = 5) {
  const n = y.length;
  const ret = new Float64Array(n);
  let hold = 0, bHold = 1, trades = 0;
  for (let t = start; t < n - 1; t++) {
    // return of the position held over (t, t+1]
    if (hold !== 0) {
      const ry = Math.exp(y[t + 1] - y[t]) - 1, rx = Math.exp(x[t + 1] - x[t]) - 1;
      ret[t + 1] += hold * (ry - bHold * rx) / (1 + Math.abs(bHold));
    }
    const target = t >= start ? pos[t] : 0;
    if (target !== hold) {            // order at close t, filled at close t+1 (one-day delay)
      const turnover = (hold !== 0 ? 1 : 0) + (target !== 0 ? 1 : 0);
      ret[t + 1] -= turnover * 2 * costBps / 1e4 / 2;
      if (target !== 0) { bHold = Number.isFinite(beta[t]) ? beta[t] : 1; trades++; }
      hold = target;
    }
  }
  let eq = 1;
  const equity = new Float64Array(n);
  for (let t = 0; t < n; t++) { eq *= 1 + ret[t]; equity[t] = eq; }
  return { ret, equity, trades, sharpe: sharpe(ret.slice(start)) };
}

export function sharpe(r) {
  let n = 0, s = 0, s2 = 0;
  for (const v of r) { if (Number.isFinite(v)) { n++; s += v; s2 += v * v; } }
  if (n < 3) return NaN;
  const m = s / n, sd = Math.sqrt((s2 - n * m * m) / (n - 1));
  return sd > 0 ? m / sd * Math.sqrt(252) : NaN;
}

export function rmse(a, b, lo = 0) {
  let n = 0, s = 0;
  for (let i = lo; i < a.length; i++) { const d = a[i] - b[i]; if (Number.isFinite(d)) { n++; s += d * d; } }
  return Math.sqrt(s / n);
}

// log-likelihood surface over (delta, measurement-noise multiplier): the MLE landscape, computed live
export function likelihoodSurface(y, x, nForm, deltas, rmults) {
  const o = simpleOLS(y, x, 0, nForm);
  const h0 = o.residSd * o.residSd, c = x[0];
  const xc = Array.from(x, v => v - c);
  return rmults.map(rm => deltas.map(d => dynregFilter(y.slice(0, nForm), xc.slice(0, nForm), d * h0, d * h0,
    rm * h0, { a0: y[0], b0: 1, burn: 2 }).loglik));
}

export function logspace(a, b, n) {
  return Array.from({ length: n }, (_, i) => Math.pow(10, a + (b - a) * i / (n - 1)));
}
