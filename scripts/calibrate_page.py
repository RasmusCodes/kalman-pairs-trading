"""Calibrate the two-sided Page CUSUM threshold h (k = 0.5) for an in-control average run length of 250 days."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from kpt.stats.breaks import calibrate_page_h, page_cusum_arl0  # noqa: E402

h = calibrate_page_h(k=0.5, arl0=250.0)
print(f"h = {h:.3f}; check ARL0 = {page_cusum_arl0(0.5, h, n=20000, reps=200, seed=99):.0f} days")
