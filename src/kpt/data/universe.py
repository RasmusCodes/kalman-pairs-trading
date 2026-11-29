"""Named case-study pairs (configurable in configs/pairs.yaml).

These pairs are chosen by hand, today, among companies that still exist: they are CASE STUDIES, not a sample for
inference (survivorship and selection bias). Nothing here assumes any pair is cointegrated; the lab tests it.
The survivorship-free evidence comes from the point-in-time CRSP study (kpt.research.crsp_study).
"""
from __future__ import annotations

import pathlib

import yaml

DEFAULT_CONFIG = pathlib.Path(__file__).resolve().parents[1] / "configs" / "pairs.yaml"


def load_pairs(path=None) -> list[dict]:
    p = pathlib.Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    out = []
    for grp in cfg["groups"]:
        for pr in grp["pairs"]:
            d = {"group": grp["name"], **pr}
            d["id"] = f"{pr['y']}/BASKET" if pr.get("basket") else f"{pr['y']}/{pr['x']}"
            out.append(d)
    return out


def tickers(pairs) -> list[str]:
    s = set()
    for p in pairs:
        s.add(p["y"])
        s.add(p["x"])
        for b in p.get("basket", []):
            s.add(b)
    return sorted(s)
