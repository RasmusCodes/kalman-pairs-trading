"""CRSP study panel: point-in-time S&P 500 members in technology, semiconductor and industrial industries.

Why CRSP: the free price panel only contains companies that still exist (survivorship), and it has no quotes.
CRSP gives (i) historical S&P 500 membership (who was in the index ON the formation date), (ii) delisting returns
(what a holder actually got when a company was acquired or failed), (iii) closing bid and ask quotes, used as a
point-in-time estimate of the half-spread, and (iv) point-in-time SIC codes -> Fama-French 48 industries.

Input: a directory of daily panels (index = trading date, columns = PERMNO as strings) plus ``monthly.parquet``
(permno, date, ff48, member, permco, ticker, comnam), as written by ``kpt.data.wrds.build_panels`` (scripts/
pull_crsp_wrds.py). Set KPT_CRSP_DIR to point at it. Raw CRSP data are licensed and never committed or published;
only derived, aggregated results leave the machine.

    panel_prc.parquet     |PRC|, the RAW price: the $5 filter and per-share commissions must use it
    panel_close.parquet   |PRC| / CFACPR (split-adjusted); open / bid / ask the same way
    panel_dvol.parquet    |PRC| x VOL, the traded dollar volume (the 21-day ADV of the impact cost is built from it)
    panel_volume.parquet  VOL x CFACSHR             panel_tr.parquet   total return incl. CRSP's daily delisting return
    panel_member.parquet  S&P 500 member on the day (bool)        panel_mcap.parquet   market capitalisation ($M)

Correction (2026-12-03, docs/PREREGISTRATION.md Amendment 2): the first study panel read split-ADJUSTED closes as if
they were raw prices. Adjusted prices embed later splits, so the $5 filter dropped future heavy splitters (a look-ahead)
and commissions per share were overstated. ``build_study_panel`` now requires ``panel_prc``.

Correction (2026-12-05, docs/DATA.md): dollar volume was panel_close x panel_volume = |PRC| x VOL x CFACSHR / CFACPR.
It equals the traded |PRC| x VOL only where CRSP's price and share factors agree; before a later spin-off CFACPR
exceeds CFACSHR and the product understated dollar volume. ``build_study_panel`` now requires ``panel_dvol``.

Output (``build_study_panel``): compact float32 arrays for the selected PERMNOs and dates, saved as
data/processed/crsp_study.npz + crsp_securities.csv.
"""
from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET_FF48 = {36: "Chips", 35: "Comps", 37: "LabEq", 34: "BusSv", 21: "Mach", 22: "ElcEq", 24: "Aero", 40: "Trans"}
GROUP_OF = {36: "Semiconductors & electronic equipment", 35: "Technology hardware", 37: "Technology hardware",
            34: "Software & business services", 21: "Industrials", 22: "Industrials", 24: "Industrials",
            40: "Industrials"}


def default_src() -> pathlib.Path:
    env = os.environ.get("KPT_CRSP_DIR")
    if env:
        return pathlib.Path(env)
    return pathlib.Path(__file__).resolve().parents[3] / "data" / "panels_crsp"


@dataclass
class StudyPanel:
    dates: np.ndarray          # datetime64[D] (T,)
    permnos: np.ndarray        # (A,) int
    names: list                # latest ticker per permno
    close: np.ndarray          # adjusted close = total-return index (T, A); NaN when no return that day
    open: np.ndarray           # adjusted open = TRI * OPENPRC / PRC
    raw_close: np.ndarray      # |PRC|
    half_spread: np.ndarray    # trailing 21-day median of (ask - bid) / (ask + bid), known at t
    vol: np.ndarray            # trailing 63-day s.d. of log returns
    adv: np.ndarray            # trailing 21-day mean dollar volume
    member: np.ndarray         # bool (T, A)
    ff48: np.ndarray           # int16 (T, A) point-in-time industry (0 = unknown)
    mcap: np.ndarray           # $M
    permco: np.ndarray         # (A,)
    meta: dict

    @property
    def T(self) -> int:
        return len(self.dates)


def build_study_panel(src_dir=None, out_dir="data/processed", start: str = "1990-01-01", end: str = "2024-12-31",
                      ff48=TARGET_FF48) -> pathlib.Path:
    src = pathlib.Path(src_dir) if src_dir else default_src()
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mo = pd.read_parquet(src / "monthly.parquet",
                         columns=["permno", "date", "ff48", "member", "permco", "ticker", "comnam"])
    mo = mo[(mo["date"] >= pd.Timestamp(start)) & (mo["date"] <= pd.Timestamp(end))]
    keep = sorted(mo.loc[mo["member"] & mo["ff48"].isin(list(ff48)), "permno"].unique())
    cols = [str(p) for p in keep]

    def load(field):
        df = pd.read_parquet(src / f"panel_{field}.parquet")
        df = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        return df.reindex(columns=cols)

    tr = load("tr")
    dates = tr.index
    for name, why in (("prc", "raw |PRC|: adjusted prices must not drive filters or commissions"),
                      ("dvol", "|PRC| x VOL: adjusted close x adjusted volume is not the traded dollar volume")):
        if not (src / f"panel_{name}.parquet").exists():
            raise FileNotFoundError(f"panel_{name}.parquet ({why}) is required: build the panels with "
                                    "scripts/pull_crsp_wrds.py build")
    close_raw = load("prc").abs()                  # RAW price: $5 filter, per-share commissions
    close_adj = load("close").abs()                # split-adjusted, only used for same-day ratios
    open_raw = load("open").abs()
    bid, ask = load("bid"), load("ask")
    dvol = load("dvol")                            # |PRC| x VOL, traded dollars
    member = load("member").fillna(False).astype(bool)
    mcap = load("mcap")
    # total-return index: cumulative log return; NaN on days without a return
    lr = np.log1p(tr.to_numpy(float))
    cum = np.nancumsum(np.where(np.isfinite(lr), lr, 0.0), axis=0)
    tri = np.where(np.isfinite(lr), np.exp(cum), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        adj_open = tri * open_raw.to_numpy(float) / close_adj.to_numpy(float)   # same-day ratio, both adjusted
        b, a = bid.to_numpy(float), ask.to_numpy(float)
        rel = (a - b) / (a + b)
        rel = np.where((b > 0) & (a > b) & (rel < 0.2), rel, np.nan)
    hs = pd.DataFrame(rel).rolling(21, min_periods=5).median().to_numpy()
    adv = pd.DataFrame(dvol.to_numpy(float)).rolling(21, min_periods=5).mean().to_numpy()
    r = np.diff(np.log(tri), axis=0, prepend=np.nan)
    vol = pd.DataFrame(r).rolling(63, min_periods=20).std().to_numpy()
    # point-in-time FF48: the month-end value applies from that month-end onward
    f = mo.pivot_table(index="date", columns="permno", values="ff48", aggfunc="last")
    f.columns = [str(c) for c in f.columns]
    f = f.reindex(columns=cols).reindex(dates.union(f.index)).sort_index().ffill().reindex(dates)
    ff = np.nan_to_num(f.to_numpy(float), nan=0).astype(np.int16)
    last = mo.sort_values("date").groupby("permno").last()
    names = [str(last.loc[p, "ticker"]) if p in last.index else str(p) for p in keep]
    permco = np.array([int(last.loc[p, "permco"]) if p in last.index and pd.notna(last.loc[p, "permco"]) else -p
                       for p in keep])
    fn = out / "crsp_study.npz"
    np.savez_compressed(
        fn, dates=dates.to_numpy().astype("datetime64[D]"), permnos=np.array(keep), names=np.array(names),
        close=tri.astype(np.float32), open=adj_open.astype(np.float32),
        raw_close=close_raw.to_numpy(np.float32), half_spread=hs.astype(np.float32), vol=vol.astype(np.float32),
        adv=adv.astype(np.float32), member=member.to_numpy(bool), ff48=ff, mcap=mcap.to_numpy(np.float32),
        permco=permco)
    pd.DataFrame({"permno": keep, "ticker": names, "permco": permco,
                  "comnam": [str(last.loc[p, "comnam"]) if p in last.index else "" for p in keep]}).to_csv(
        out / "crsp_securities.csv", index=False)
    return fn


def load_study_panel(path="data/processed/crsp_study.npz") -> StudyPanel:
    z = np.load(path, allow_pickle=False)
    return StudyPanel(z["dates"], z["permnos"], [str(s) for s in z["names"]], z["close"].astype(float),
                      z["open"].astype(float), z["raw_close"].astype(float), z["half_spread"].astype(float),
                      z["vol"].astype(float), z["adv"].astype(float), z["member"], z["ff48"],
                      z["mcap"].astype(float), z["permco"], {"path": str(path)})
