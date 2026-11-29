"""Download (or refresh) daily bars for every ticker in configs/pairs.yaml into data/raw/yahoo/ (git-ignored).

    python scripts/fetch_yahoo.py [--force] [--start 2005-01-01]
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kpt.data import universe, yahoo  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
ap.add_argument("--start", default="2005-01-01")
a = ap.parse_args()
pairs = universe.load_pairs()
tks = universe.tickers(pairs)
man = yahoo.download(tks, ROOT / "data" / "raw" / "yahoo", start=a.start, force=a.force)
print(f"{len(tks)} tickers, manifest digest {man.digest()}")
