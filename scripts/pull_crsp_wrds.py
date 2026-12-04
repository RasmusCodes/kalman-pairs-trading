"""Download the study's CRSP inputs from WRDS and build the daily panels (see kpt/data/wrds.py and docs/DATA.md).

    python scripts/pull_crsp_wrds.py check                                   # zero-row run of every query
    python scripts/pull_crsp_wrds.py pull  --start 1990-01-01 --end 2024-12-31   # all S&P 500 ever-members
    python scripts/pull_crsp_wrds.py build                                   # raw tables -> panels (KPT_CRSP_DIR layout)
    python scripts/pull_crsp_wrds.py verify --ref <existing panel dir>       # compare cell by cell

Then run scripts/run_crsp_study.py build (it reads data/panels_crsp, or KPT_CRSP_DIR when set). Needs a WRDS
account: the username from WRDS_USERNAME or the libpq password file; libpq reads the password itself.
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    from kpt.data import wrds

    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "pull", "build", "verify"])
    ap.add_argument("--start", default="1990-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--permnos", default="", help="comma list; default = all S&P 500 ever-members")
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "wrds"))
    ap.add_argument("--panels", default=str(ROOT / "data" / "panels_crsp"))
    ap.add_argument("--siccodes", default=None, help="path to Siccodes48.zip (default: download from Ken French)")
    ap.add_argument("--dsf-dir", default=None, help="build: yearly dsf_YYYY.parquet from another pull of the same vintage")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    permnos = [int(p) for p in a.permnos.split(",") if p.strip()] or None
    if a.action == "check":
        print("queries OK:", wrds.check_queries())
    elif a.action == "pull":
        wrds.pull(a.raw, a.start, a.end, permnos, force=a.force)
    elif a.action == "build":
        wrds.build_panels(a.raw, a.panels, siccodes=a.siccodes, dsf_dir=a.dsf_dir, permnos=permnos, start=a.start,
                          end=a.end)
    elif a.action == "verify":
        print(json.dumps(wrds.verify(a.panels, a.ref), indent=1))
