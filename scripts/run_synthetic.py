"""Synthetic known-truth experiments SYN1-SYN4 (kpt.research.synthetic_studies) -> results/synthetic/.

    python scripts/run_synthetic.py [--seeds 30] [--det-seeds 100] [--workers 4]
"""
import argparse
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _init():
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


if __name__ == "__main__":
    import pandas as pd
    from kpt.research import synthetic_studies as ss

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--det-seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = ROOT / "results" / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(scen, kw, 1000 + s) for scen, kw in ss.DGPS for s in range(a.seeds)]
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for i, r in enumerate(ex.map(ss.syn_one, jobs, chunksize=2)):
            rows += r
            if (i + 1) % 20 == 0:
                print(f"SYN1/3 {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(out / "syn_tracking_trading.csv", index=False)
    # SYN2: null paths for calibration (seeds 9000+), evaluation paths (seeds 5000+) for all scenarios
    jobs_null = [("constant", 9000 + s) for s in range(a.det_seeds)]
    jobs_eval = [(scen, 5000 + s) for scen in ("constant", "break", "breakdown") for s in range(a.det_seeds)]
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        null = list(ex.map(ss.monitor_paths, jobs_null, chunksize=4))
        print(f"SYN2 null paths {time.time() - t0:.0f}s", flush=True)
        ev = list(ex.map(ss.monitor_paths, jobs_eval, chunksize=4))
    thr = ss.calibrate_thresholds(null, far=0.20)
    import json
    (out / "syn_detection_thresholds.json").write_text(json.dumps(thr, indent=1))
    ss.detection_table(ev, thr).to_csv(out / "syn_detection_summary.csv", index=False)
    print(f"done {time.time() - t0:.0f}s")
