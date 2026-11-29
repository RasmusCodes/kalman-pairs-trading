"""Write web/test/parity.json: inputs and Python outputs that the browser engine (web/kpt.js) must reproduce."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kpt.data.synthetic import make_pair  # noqa: E402
from kpt.ssm.fast import dynreg_filter, chan_q  # noqa: E402
from kpt.stats.ols import rolling_ols, simple_ols  # noqa: E402
from kpt.research.case_studies import _positions, clean  # noqa: E402

cases = []
QA, QB, QAB = chan_q(1e-6, 1e-6, 4.0)       # uncentred (Chan) structure expressed in centred coordinates
for scen, seed, qa, qb, h, qab in [("rw_beta", 3, 2e-6, 4e-5, 1e-4, 0.0), ("constant", 4, 1e-7, 1e-7, 4e-5, 0.0),
                                   ("break", 5, 1e-5, 1e-5, 2e-4, 0.0), ("sine", 6, QA, QB, 1e-4, QAB)]:
    sp = make_pair(scen, n=400, seed=seed)
    c = float(sp.x[0])
    f = dynreg_filter(sp.y, sp.x - c, qa, qb, h, a0=float(sp.y[0]), b0=1.0, burn=2, q_ab=qab)
    ro = rolling_ols(sp.y, sp.x, 60)
    so = simple_ols(sp.y[:200], sp.x[:200])
    z = f.v / np.sqrt(f.F)
    cases.append({"name": f"{scen}-{seed}", "y": sp.y.tolist(), "x": sp.x.tolist(), "center": c,
                  "params": {"qa": qa, "qb": qb, "h": h, "qab": qab, "a0": float(sp.y[0]), "b0": 1.0, "burn": 2},
                  "expect": {"beta_filt": f.beta_filt.tolist(), "alpha_filt": f.alpha_filt.tolist(), "v": f.v.tolist(),
                             "F": f.F.tolist(), "loglik": f.loglik, "p22_filt": f.P_filt[:, 2].tolist(),
                             "roll60_beta_insample": ro["beta"].tolist(), "static_200": list(so[:3]),
                             "positions": _positions(z, 2.0, 0.5, 4.0).tolist()}})
fn = ROOT / "web" / "test" / "parity.json"
fn.write_text(json.dumps(clean({"generated_by": "scripts/make_parity.py", "cases": cases}), allow_nan=False))
print(fn, len(cases), "cases")
