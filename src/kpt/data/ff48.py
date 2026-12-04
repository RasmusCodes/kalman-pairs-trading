"""Fama-French 48 industries from Ken French's official SIC-code file (Siccodes48.zip).

The file lists, for each industry, one or more SIC ranges ("0100-0199"). A SIC code that falls in no range belongs to
industry 48, 'Other'. Source: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
"""
from __future__ import annotations

import io
import os
import pathlib
import re
import zipfile

import numpy as np
import pandas as pd

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes48.zip"


def _read_text(path) -> str:
    p = pathlib.Path(path)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            return z.read(z.namelist()[0]).decode("latin-1")
    return p.read_text(encoding="latin-1")


def load_definitions(path=None, cache_dir="data/raw/french") -> pd.DataFrame:
    """Rows (ind_num, ind_short, ind_name, sic_lo, sic_hi). ``path`` or $KPT_SICCODES48, else download once."""
    path = path or os.environ.get("KPT_SICCODES48")
    if path is None:
        cache = pathlib.Path(cache_dir) / "Siccodes48.zip"
        if not cache.exists():
            import requests
            cache.parent.mkdir(parents=True, exist_ok=True)
            r = requests.get(URL, timeout=60, headers={"User-Agent": "Mozilla/5.0 (compatible; research-script)"})
            r.raise_for_status()
            cache.write_bytes(r.content)
        path = cache
    rows, cur = [], None
    for ln in _read_text(path).splitlines():
        m = re.match(r"^\s*(\d+)\s+(\S+)\s+(.*\S)\s*$", ln)
        r = re.match(r"^\s+(\d{4})-(\d{4})", ln)
        if r and cur:
            rows.append({**cur, "sic_lo": int(r.group(1)), "sic_hi": int(r.group(2))})
        elif m and not r:
            cur = {"ind_num": int(m.group(1)), "ind_short": m.group(2), "ind_name": m.group(3)}
    return pd.DataFrame(rows)


def map_sic(sic, defs: pd.DataFrame) -> np.ndarray:
    """FF48 industry number for each SIC code (48 'Other' when unmatched; NaN when the SIC code is missing or 0)."""
    s = pd.Series(sic, dtype="float64")
    out = np.full(len(s), np.nan)
    lo, hi, num = defs["sic_lo"].to_numpy(), defs["sic_hi"].to_numpy(), defs["ind_num"].to_numpy()
    for i, v in enumerate(s.to_numpy()):
        if not np.isfinite(v) or v <= 0:
            continue
        hit = np.flatnonzero((lo <= v) & (hi >= v))
        out[i] = num[hit[0]] if len(hit) else 48
    return out
