"""Command line: ``kpt <command>``.

    kpt serve [--port 8820]            research terminal + API on http://127.0.0.1:8820
    kpt crsp build|signals|validate|test|explore   the pre-registered CRSP study (needs CRSP panels, see docs/DATA.md)
    kpt cases                          case studies of the named pairs (needs data/raw/yahoo, see scripts/fetch_yahoo.py)
    kpt synthetic [--seeds 30]         known-truth experiments
    kpt demo                           filter a synthetic pair and print what every model estimates (no data needed)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kpt", description="Kalman pairs-trading laboratory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8820)
    s.add_argument("--host", default="127.0.0.1")
    c = sub.add_parser("crsp")
    c.add_argument("stage", choices=["build", "signals", "validate", "test", "explore"])
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--confirm", action="store_true")
    sub.add_parser("cases")
    y = sub.add_parser("synthetic")
    y.add_argument("--seeds", type=int, default=30)
    sub.add_parser("demo")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("kpt.api.app:app", host=a.host, port=a.port, log_level="info")
    elif a.cmd == "crsp":
        args = [sys.executable, str(ROOT / "scripts" / "run_crsp_study.py"), a.stage, "--workers", str(a.workers)]
        if a.confirm:
            args.append("--confirm")
        return subprocess.call(args)
    elif a.cmd == "cases":
        from .research.case_studies import run_all
        run_all()
    elif a.cmd == "synthetic":
        return subprocess.call([sys.executable, str(ROOT / "scripts" / "run_synthetic.py"), "--seeds", str(a.seeds)])
    elif a.cmd == "demo":
        import numpy as np

        from .data.synthetic import make_pair
        from .signals.hedges import build_model
        sp = make_pair("rw_beta", n=1000, seed=1)
        out = {}
        for spec in ("STATIC", "ROLL120", "KF-d0.001", "KF-MLE", "KF-SPREAD"):
            sig = build_model(spec).compute(sp.y, sp.x, 500)
            out[spec] = {"beta_rmse": float(np.sqrt(np.nanmean((sig.beta[500:] - sp.beta[500:]) ** 2))),
                         "z_last": float(sig.z[-1])}
        print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
