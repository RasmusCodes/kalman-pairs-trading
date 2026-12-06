"""Run the pre-registered CRSP study (docs/PREREGISTRATION.md).

    python scripts/run_crsp_study.py build      # CRSP panels (KPT_CRSP_DIR) -> data/processed/crsp_study.npz
    python scripts/run_crsp_study.py signals    # pair selection + all model signals, cached per period
    python scripts/run_crsp_study.py validate   # dev + validation backtests -> configs/frozen_test_config.json
    python scripts/run_crsp_study.py test       # the look at the test split (logged; another look needs --confirm)
    python scripts/run_crsp_study.py explore    # secondary analyses S1-S7
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    from kpt.data.crsp import build_study_panel
    from kpt.research import crsp_study as cs

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "signals", "validate", "test", "explore"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--confirm", action="store_true", help="allow another look at the test split")
    a = ap.parse_args()
    panel = ROOT / "data" / "processed" / "crsp_study.npz"
    sig = ROOT / "results" / "crsp" / "signals"
    out = ROOT / "results" / "crsp"
    if a.stage == "build":
        print(build_study_panel(out_dir=ROOT / "data" / "processed"))
    elif a.stage == "signals":
        cs.stage_signals(panel, sig, workers=a.workers)
    elif a.stage == "validate":
        print(json.dumps(cs.stage_validate(panel, sig, out), indent=1))
    elif a.stage == "test":
        r = cs.stage_test(panel, sig, out, confirm=a.confirm)
        print(json.dumps(r["tests"], indent=1, default=float))
    elif a.stage == "explore":
        print(cs.stage_explore(panel, sig, out))
