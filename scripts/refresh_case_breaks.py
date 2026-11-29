"""Recompute only the break diagnostics and the opportunity analytics of existing case files (fast)."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kpt.research.case_studies import break_diagnostics, clean, frozen_configs, load_wide, opportunity_now, pair_market  # noqa: E402

W = load_wide()
frozen = frozen_configs()
for fn in sorted((ROOT / "results" / "cases").glob("*.json")):
    r = json.loads(fn.read_text(encoding="utf-8"))
    mk, _ = pair_market(W, [r["y"], r["x"]])
    ly, lx = np.log(mk.close[:, 0]), np.log(mk.close[:, 1])
    r["breaks"] = break_diagnostics(ly, lx, mk.dates, days=252)
    r["opportunity"] = opportunity_now(ly, lx, mk, frozen, breaks=r["breaks"])
    fn.write_text(json.dumps(clean(r), allow_nan=False), encoding="utf-8")
    o = r["opportunity"]["kalman_hedge"]
    print(r["id"], "alarms", r["breaks"]["page_alarms"][-2:], "tradable", o["tradable"], o["reasons"][:2])
