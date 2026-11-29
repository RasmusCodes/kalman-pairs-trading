"""Walk-forward machinery shared by the CRSP study and the case studies.

period k:   [form_start, form_end) formation  ->  [trade_start = form_end, trade_end) trading
Everything estimated on a period uses data before ``form_end``; the filters then run forward through the trading
window one day at a time. Pair selection, model fitting and signal computation happen inside one function per
period so that the multiprocessing workers share nothing but the read-only panel.
"""
from __future__ import annotations

import pathlib
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..signals.hedges import build_model
from ..stats.breaks import page_cusum
from ..stats.ols import simple_ols
from ..stats.ou import fit_ou
from ..stats.unitroot import engle_granger

PAGE_K = 0.5
PAGE_H = 4.389   # two-sided Page CUSUM, k = 0.5: in-control ARL ~ 250 days under iid N(0,1) (scripts/calibrate_page.py)

SPECS = ["STATIC", "EG", "ROLL60", "ROLL120", "ROLL250", "KF-MLE", "KF-d1e-06", "KF-d1e-05", "KF-d0.0001",
         "KF-d0.001", "KF-d0.01", "KF-d0.1", "CHAN-d0.0001", "KF-SPREAD"]
FAMILIES = {
    "static": ["STATIC"],
    "engle_granger": ["EG"],
    "rolling": ["ROLL60", "ROLL120", "ROLL250"],
    "kalman_hedge": ["KF-MLE", "KF-d1e-06", "KF-d1e-05", "KF-d0.0001", "KF-d0.001", "KF-d0.01", "KF-d0.1",
                     "CHAN-d0.0001"],
    "kalman_spread": ["KF-SPREAD"],
}
SPLITS = {"dev": ("1995-01-01", "2004-12-31"), "val": ("2005-01-01", "2012-12-31"), "test": ("2013-01-01", "2024-12-31")}


@dataclass
class Period:
    k: int
    form_start: int
    form_end: int
    trade_end: int
    split: str
    trade_start_date: str
    trade_end_date: str

    @property
    def trade_start(self) -> int:
        return self.form_end


def make_periods(dates: np.ndarray, form_len: int = 504, trade_len: int = 126, splits=SPLITS) -> list[Period]:
    dates = np.asarray(dates).astype("datetime64[D]")
    first = np.datetime64(min(v[0] for v in splits.values()))
    last = np.datetime64(max(v[1] for v in splits.values()))
    t0 = int(np.searchsorted(dates, first))
    out = []
    k = 0
    t = t0
    while t < len(dates) and dates[t] <= last:
        if t - form_len < 0:
            t += trade_len
            continue
        te = min(len(dates), t + trade_len)
        d = dates[t]
        split = next((s for s, (a, b) in splits.items() if np.datetime64(a) <= d <= np.datetime64(b)), None)
        if split is not None:
            out.append(Period(k, t - form_len, t, te, split, str(d), str(dates[te - 1])))
            k += 1
        t += trade_len
    return out


def select_pairs(P, per: Period, n_pairs: int = 20, max_per_stock: int = 2, min_valid: float = 0.95,
                 min_price: float = 5.0, industries=None) -> list[dict]:
    fs, fe = per.form_start, per.form_end
    last = fe - 1
    close = P.close[fs:fe]
    valid = np.isfinite(close).mean(axis=0)
    ind = P.ff48[last]
    ok = (P.member[last] & np.isfinite(P.close[last]) & (P.raw_close[last] >= min_price) & (valid >= min_valid)
          & (ind > 0))
    if industries is not None:
        ok &= np.isin(ind, list(industries))
    cand = []
    lr = np.diff(np.log(close), axis=0)
    for g in np.unique(ind[ok]):
        idx = np.flatnonzero(ok & (ind == g))
        if len(idx) < 2:
            continue
        R = pd.DataFrame(lr[:, idx])
        C = R.corr(min_periods=int(0.9 * (fe - fs - 1))).to_numpy()
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if P.permco[i] == P.permco[j] or not np.isfinite(C[a, b]):
                    continue
                cand.append((C[a, b], i, j, int(g)))
    cand.sort(key=lambda r: -r[0])
    used: dict[int, int] = {}
    out = []
    for c, i, j, g in cand:
        if used.get(i, 0) >= max_per_stock or used.get(j, 0) >= max_per_stock:
            continue
        mi, mj = P.mcap[last, i], P.mcap[last, j]
        y, x = (i, j) if (np.nan_to_num(mi) >= np.nan_to_num(mj)) else (j, i)
        out.append({"y": int(y), "x": int(x), "corr": float(c), "ff48": g,
                    "pair_id": f"{P.names[y]}/{P.names[x]}#{per.k}",
                    "y_name": P.names[y], "x_name": P.names[x],
                    "y_permno": int(P.permnos[y]), "x_permno": int(P.permnos[x])})
        used[i] = used.get(i, 0) + 1
        used[j] = used.get(j, 0) + 1
        if len(out) >= n_pairs:
            break
    return out


def break_monitor(y, x, n_form: int, k: float = PAGE_K, h: float = PAGE_H) -> dict:
    """Page CUSUM on standardised OU innovations of the frozen formation spread; returns cumulative alarms."""
    a, b, _, _ = simple_ols(y[:n_form], x[:n_form])
    s = y - a - b * x
    f = fit_ou(s[:n_form])
    u = np.full(len(s), np.nan)
    u[1:] = (s[1:] - f.c - f.phi * s[:-1]) / f.sigma_u
    pc = page_cusum(u[n_form:], k, h, reset=False)
    alarm = np.zeros(len(s) - n_form, bool)
    if len(pc.alarms):
        alarm[pc.alarms[0]:] = True
    return {"alarm": alarm, "first_alarm": int(pc.alarms[0]) if len(pc.alarms) else None,
            "ou_phi": f.phi, "ou_half_life": f.half_life}


def hedge_quality(y, x, beta, n_form: int, end: int) -> dict:
    """Variance of one-step hedged returns dy_t - beta_{t-1} dx_t over the trading window."""
    dy, dx = np.diff(y), np.diff(x)
    b_prev = beta[:-1]
    e = dy - b_prev * dx
    w = e[n_form - 1:end - 1]
    w = w[np.isfinite(w)]
    return {"hedged_var": float(np.mean(w ** 2)) if len(w) else np.nan, "n": int(len(w))}


def period_signals(P, per: Period, specs=SPECS, n_pairs: int = 20) -> dict:
    """Select pairs and compute every model's signals for one period (the unit of parallel work)."""
    pairs = select_pairs(P, per, n_pairs=n_pairs)
    fs, fe, te = per.form_start, per.form_end, per.trade_end
    n_form = fe - fs
    out = {"period": asdict(per), "pairs": [], "programs": {s: [] for s in specs}, "diag": []}
    for pr in pairs:
        y = np.log(P.close[fs:te, pr["y"]])
        x = np.log(P.close[fs:te, pr["x"]])
        # keep the formation window gap-free for the estimators: forward-fill isolated gaps in formation only
        yf = pd.Series(y[:n_form]).ffill().bfill().to_numpy()
        xf = pd.Series(x[:n_form]).ffill().bfill().to_numpy()
        y = np.concatenate([yf, y[n_form:]])
        x = np.concatenate([xf, x[n_form:]])
        eg = engle_granger(yf, xf)
        bm = break_monitor(y, x, n_form)
        pr = {**pr, "eg_pvalue": eg.pvalue, "eg_stat": eg.stat, "ou_half_life": bm["ou_half_life"],
              "ou_phi": bm["ou_phi"], "first_alarm": bm["first_alarm"]}
        out["pairs"].append(pr)
        for spec in specs:
            try:
                sig = build_model(spec).compute(y, x, n_form)
            except Exception as exc:  # noqa: BLE001 - a failed fit makes that pair untradable for that model
                out["diag"].append({"pair_id": pr["pair_id"], "spec": spec, "error": repr(exc)[:200]})
                continue
            sl = slice(n_form, None)
            tradable = True
            if spec == "EG":
                tradable = bool(sig.info.get("tradable", False))
            info = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                    for k, v in sig.info.items() if not isinstance(v, (np.ndarray, list, dict))}
            out["programs"][spec].append({
                "pair_id": pr["pair_id"], "ia": pr["y"], "ib": pr["x"], "t0": fe, "t1": te,
                "z": sig.z[sl].astype(np.float32), "beta": sig.beta[sl].astype(np.float32),
                "spread_sd": sig.spread_sd[sl].astype(np.float32), "vol_mult": sig.vol_mult[sl].astype(np.float32),
                "alarm": bm["alarm"], "tradable": tradable, "info": info})
            hq = hedge_quality(y, x, sig.beta, n_form, len(y))
            pe = sig.innov[sl]
            pe = pe[np.isfinite(pe)]
            out["diag"].append({"pair_id": pr["pair_id"], "spec": spec, "period": per.k, "split": per.split,
                                "hedged_var": hq["hedged_var"], "pred_mse": float(np.mean(pe ** 2)) if len(pe) else np.nan,
                                "beta_end_form": float(sig.beta[n_form - 1]),
                                "beta_mean_abs_change": float(np.nanmean(np.abs(np.diff(sig.beta[sl])))),
                                **{f"info_{k}": v for k, v in info.items() if isinstance(v, (int, float))}})
    return out


# ------------------------------------------------------------------------------------- worker plumbing
_PANEL = None


def _init_worker(panel_path: str):
    import os
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    global _PANEL
    from ..data.crsp import load_study_panel
    _PANEL = load_study_panel(panel_path)


def _run_one(args):
    per, specs, out_dir = args
    import pickle
    fn = pathlib.Path(out_dir) / f"period_{per.k:03d}.pkl"
    if fn.exists():
        return str(fn)
    res = period_signals(_PANEL, per, specs)
    tmp = fn.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(fn)
    return str(fn)
