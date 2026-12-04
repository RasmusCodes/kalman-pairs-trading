"""Case studies of the named pairs (configs/pairs.yaml) with the frozen CRSP configurations, and the CAT basket
analysis -> results/cases/."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    from kpt.research import basket
    from kpt.research.case_studies import run_all
    run_all()
    basket.run()
