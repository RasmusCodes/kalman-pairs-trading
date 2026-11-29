// Parity check of web/kpt.js against Python outputs (web/test/parity.json).
// Node (CI): node web/test/run_node.mjs      Browser: open web/test/parity.html through any http server.
import * as K from "../kpt.js";

export function runParity(data) {
  const res = [];
  const close = (a, b, tol) => (a === null || b === null || !Number.isFinite(a) || !Number.isFinite(b))
    ? (a === null || !Number.isFinite(a)) === (b === null || !Number.isFinite(b)) : Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));
  const maxdiff = (u, v) => { let m = 0; for (let i = 0; i < v.length; i++) { if (v[i] !== null && Number.isFinite(u[i])) m = Math.max(m, Math.abs(u[i] - v[i])); } return m; };
  for (const c of data.cases) {
    const p = c.params;
    const xc = c.x.map(v => v - c.center);
    const f = K.dynregFilter(c.y, xc, p.qa, p.qb, p.h, { a0: p.a0, b0: p.b0, burn: p.burn, qab: p.qab });
    const z = Array.from(f.v, (v, i) => v / Math.sqrt(f.F[i]));
    const ro = K.rollingOLS(c.y, c.x, 60, false);
    const so = K.simpleOLS(c.y, c.x, 0, 200);
    const pos = K.positions(z, 2.0, 0.5, 4.0);
    const checks = {
      beta_filt: maxdiff(f.betaFilt, c.expect.beta_filt) < 1e-9,
      alpha_filt: maxdiff(f.alphaFilt, c.expect.alpha_filt) < 1e-9,
      innovation: maxdiff(f.v, c.expect.v) < 1e-9,
      F: maxdiff(f.F, c.expect.F) < 1e-9,
      p22: maxdiff(f.p22Filt, c.expect.p22_filt) < 1e-12,
      loglik: close(f.loglik, c.expect.loglik, 1e-9),
      rolling_ols: maxdiff(ro.beta, c.expect.roll60_beta_insample) < 1e-9,
      static_ols: close(so.alpha, c.expect.static_200[0], 1e-9) && close(so.beta, c.expect.static_200[1], 1e-9) && close(so.residSd, c.expect.static_200[2], 1e-9),
      positions: pos.every((v, i) => v === c.expect.positions[i]),
    };
    for (const [k, ok] of Object.entries(checks)) res.push({ case: c.name, check: k, ok });
  }
  return res;
}
