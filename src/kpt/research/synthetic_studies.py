"""Experiments on synthetic pairs where the truth is known (no holdout needed: the data are generated).

SYN1  hedge-ratio tracking: RMSE of each model's real-time hedge ratio against the true one, and the variance of
      one-step hedged returns, across data-generating processes          -> "when does Kalman beat rolling OLS?"
SYN2  break detection: detection rate, delay and false-alarm rate of several monitors on known break dates
SYN3  trading: gross and net Sharpe of every model under each DGP
SYN4  "adapts or follows": in a relationship that breaks down (spread becomes a random walk), do the models keep
      trading, and what do those post-break trades earn?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..backtest import Backtester, BacktestConfig, CostModel, Market, PairProgram, ZERO_COSTS, summarize
from ..data.synthetic import make_pair
from ..signals.hedges import build_model
from ..signals.thresholds import ThresholdRule
from ..ssm.fast import dynreg_filter
from ..stats.breaks import cusum, page_cusum, pelt, rolling_engle_granger
from ..stats.ols import simple_ols
from ..stats.ou import fit_ou
from ..research.walkforward import PAGE_H, PAGE_K

N, N_FORM = 1000, 500
T_BREAK = 750            # SYN1/3/4: break in the middle of the 500-day trading window
SYN_SPECS = ["STATIC", "ROLL60", "ROLL120", "ROLL250", "KF-MLE", "KF-d0.0001", "KF-d0.001", "KF-d0.01", "KF-d0.1",
             "KF-SPREAD"]
DGPS = [("constant", {}), ("rw_beta", {"q_beta": 0.0005}), ("rw_beta", {"q_beta": 0.002}),
        ("rw_beta", {"q_beta": 0.005}), ("break", {"beta_jump": 0.3}), ("sine", {}), ("partial", {"sigma_rw": 0.002}),
        ("breakdown", {})]


def _dates(n):
    return pd.bdate_range("2000-01-03", periods=n).to_numpy().astype("datetime64[D]")


def _market(sp):
    py, px = sp.prices()
    close = np.column_stack([py, px])
    return Market(_dates(len(py)), ["Y", "X"], close, open=close, half_spread=np.full_like(close, 1e-4),
                  vol=Market.trailing_vol(close), adv=np.full_like(close, 2e9))


def oracle_kalman_beta(sp, n_form):
    """Kalman filter with the TRUE noise structure where one exists (rw_beta): the best achievable tracker."""
    from ..ssm.fast import chan_q

    q = sp.params.get("q_beta", 0.0) ** 2 if sp.scenario == "rw_beta" else 0.0
    c = sp.x[0]
    s2 = sp.params["sigma_s"] ** 2 / (1 - sp.params["phi"] ** 2)   # spread variance treated as white noise
    qa, qb, qab = chan_q(0.0, q, c)       # beta is a random walk in the UNcentred model -> correlated shocks
    f = dynreg_filter(sp.y, sp.x - c, qa + 1e-12, qb, s2, a0=sp.y[0], b0=1.0, burn=2, q_ab=qab)
    return f.beta_filt


def syn_one(args) -> list[dict]:
    """One replication: every model on one generated pair (SYN1 + SYN3 rows)."""
    scen, kw, seed = args
    if scen in ("break", "breakdown"):
        kw = {**kw, "t_break": T_BREAK}
    sp = make_pair(scen, n=N, seed=seed, **kw)
    mk = _market(sp)
    rows = []
    for spec in SYN_SPECS:
        sig = build_model(spec).compute(sp.y, sp.x, N_FORM)
        sl = slice(N_FORM, None)
        err = sig.beta[sl] - sp.beta[sl]
        dy, dx = np.diff(sp.y), np.diff(sp.x)
        he = (dy - sig.beta[:-1] * dx)[N_FORM - 1:]
        prog = PairProgram("Y/X", 0, 1, N_FORM, N, sig.z[sl], sig.beta[sl], sig.spread_sd[sl], sig.vol_mult[sl])
        tag = "".join(f"_{k}={v}" for k, v in kw.items() if k != "t_break")
        out = {"dgp": scen + tag, "scenario": scen, "seed": seed, "spec": spec,
               "beta_rmse": float(np.sqrt(np.nanmean(err ** 2))), "hedged_var": float(np.nanmean(he ** 2))}
        for lab, costs in (("gross", ZERO_COSTS), ("net", CostModel())):
            r = Backtester(mk, [prog], BacktestConfig(gross_per_pair=1.0, max_name_weight=1.0, costs=costs,
                                                      rule=ThresholdRule("fixed", 2.0, 0.5, 4.0, 60))).run()
            s = summarize(r.daily, r.trades, r.fills, 1e7)
            out[f"sharpe_{lab}"] = s["sharpe"] if s["n_trades"] else 0.0
            out[f"ret_{lab}"] = s["ann_return"]
            out["n_trades"] = s["n_trades"]
            if lab == "net" and sp.break_index is not None and len(r.trades):
                tb = sp.break_index
                post = r.trades[r.trades["signal_day"] >= tb]
                out["n_trades_post_break"] = int(len(post))
                out["pnl_post_break_on_gross"] = float(post["ret_on_gross"].sum()) if len(post) else 0.0
                out["n_trades_pre_break"] = int(len(r.trades) - len(post))
        rows.append(out)
    if scen == "rw_beta":
        b = oracle_kalman_beta(sp, N_FORM)
        rows.append({"dgp": rows[0]["dgp"], "scenario": scen, "seed": seed, "spec": "ORACLE-KF",
                     "beta_rmse": float(np.sqrt(np.nanmean((b[N_FORM:] - sp.beta[N_FORM:]) ** 2)))})
    return rows


# ------------------------------------------------------------------------------------------------ SYN2
D_FORM, D_MON, D_BREAK = 500, 252, 100     # formation 500 days, monitor 252 days, break 100 days into monitoring
MONITORS = {"ou_page": "Page CUSUM on OU innovations (frozen formation spread)",
            "kf_fixed_page": "Page CUSUM on Kalman innovations (delta = 1e-3)",
            "kf_mle_page": "Page CUSUM on Kalman innovations (MLE)",
            "kf_beta_dev": "Kalman hedge ratio leaves its formation band",
            "roll_eg_p": "Rolling Engle-Granger p-value (252-day window)",
            "rls_cusum": "CUSUM of recursive residuals (regression levels)"}


def _running_page(z, k=PAGE_K):
    a = b = 0.0
    out = np.empty(len(z))
    for i, v in enumerate(z):
        if np.isfinite(v):
            a = max(0.0, a + v - k)
            b = max(0.0, b - v - k)
        out[i] = max(a, b)
    return np.maximum.accumulate(out)


def monitor_paths(args) -> dict:
    """Running monitor statistics over the monitoring window (higher = more evidence of a break)."""
    scen, seed = args
    n = D_FORM + D_MON
    kw = {"t_break": D_FORM + D_BREAK} if scen in ("break", "breakdown") else {}
    sp = make_pair(scen, n=n, seed=seed, **kw)
    y, x = sp.y, sp.x
    a, b, _, _ = simple_ols(y[:D_FORM], x[:D_FORM])
    s = y - a - b * x
    f = fit_ou(s[:D_FORM])
    u = (s[1:] - f.c - f.phi * s[:-1]) / f.sigma_u
    out = {"scenario": scen, "seed": seed, "ou_page": _running_page(u[D_FORM - 1:])}
    kf = build_model("KF-d0.001").compute(y, x, D_FORM)
    out["kf_fixed_page"] = _running_page(kf.z[D_FORM:])
    km = build_model("KF-MLE").compute(y, x, D_FORM)
    out["kf_mle_page"] = _running_page(km.z[D_FORM:])
    dev = np.abs(kf.beta[D_FORM:] - kf.beta[D_FORM - 1]) / np.maximum(kf.beta_sd[D_FORM:], 1e-12)
    out["kf_beta_dev"] = np.maximum.accumulate(np.nan_to_num(dev))
    re = rolling_engle_granger(y, x, 252, 5)
    out["roll_eg_p"] = np.maximum.accumulate(np.nan_to_num(re["pvalue"][D_FORM:], nan=0.0))
    c = cusum(y[D_FORM:], x[D_FORM:])
    ratio = np.abs(c.path) / np.where(np.isfinite(c.upper) & (c.upper > 0), c.upper, np.inf)
    out["rls_cusum"] = np.maximum.accumulate(np.nan_to_num(ratio))
    out["rls_cusum_bde_reject"] = bool(c.reject)
    cps = pelt(s[D_FORM:], min_size=20)
    out["pelt_cps"] = cps
    return out


def calibrate_thresholds(null_paths: list[dict], far: float = 0.20) -> dict:
    """Per monitor: the threshold whose running maximum is exceeded within the window on ``far`` of null paths."""
    return {m: float(np.quantile([p[m][-1] for p in null_paths], 1.0 - far)) for m in MONITORS}


def detection_table(paths: list[dict], thr: dict, horizon: int = 126) -> pd.DataFrame:
    rows = []
    for scen in sorted({p["scenario"] for p in paths}):
        ps = [p for p in paths if p["scenario"] == scen]
        for m, label in MONITORS.items():
            first = []
            for p in ps:
                hit = np.flatnonzero(p[m] > thr[m])
                first.append(int(hit[0]) if len(hit) else None)
            f = pd.Series(first, dtype="float")
            if scen == "constant":
                rows.append({"scenario": scen, "monitor": label, "false_alarm_252d": float(f.notna().mean()),
                             "false_alarm_pre_break": np.nan, "detect_within_126d": np.nan, "median_delay": np.nan})
            else:
                pre = f.notna() & (f < D_BREAK)
                d = f - D_BREAK
                ok = (~pre) & d.between(0, horizon)
                rows.append({"scenario": scen, "monitor": label, "false_alarm_252d": np.nan,
                             "false_alarm_pre_break": float(pre.mean()), "detect_within_126d": float(ok.mean()),
                             "median_delay": float(d[ok].median()) if ok.any() else np.nan})
        bde = np.mean([p["rls_cusum_bde_reject"] for p in ps])
        near = [any(D_BREAK <= c_ <= D_BREAK + horizon for c_ in p["pelt_cps"]) for p in ps]
        early = [any(c_ < D_BREAK for c_ in p["pelt_cps"]) for p in ps]
        rows.append({"scenario": scen, "monitor": "BDE CUSUM 5% test (textbook bounds, not calibrated)",
                     "false_alarm_252d": float(bde) if scen == "constant" else np.nan,
                     "false_alarm_pre_break": np.nan, "detect_within_126d": float(bde) if scen != "constant" else np.nan,
                     "median_delay": np.nan})
        rows.append({"scenario": scen, "monitor": "PELT change point on the frozen spread (penalty 3 log n)",
                     "false_alarm_252d": float(np.mean([len(p["pelt_cps"]) > 0 for p in ps])) if scen == "constant" else np.nan,
                     "false_alarm_pre_break": float(np.mean(early)) if scen != "constant" else np.nan,
                     "detect_within_126d": float(np.mean(near)) if scen != "constant" else np.nan, "median_delay": np.nan})
    return pd.DataFrame(rows)
