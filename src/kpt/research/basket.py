"""CAT against a basket of industrial peers: multivariate state-space models on real data (analysis, not traded).

Two multivariate models from kpt.ssm, applied to Caterpillar and four industrial peers (Deere, Cummins, PACCAR,
United Rentals), daily log prices from 2005:

1. Kalman basket hedge - dynamic multiple regression, state = (intercept, 4 hedge weights):
       log CAT_t = a_t + sum_i w_{i,t} (log peer_i,t - c_i) + e_t,   (a, w) random walks, q = delta * h
   compared on one-step hedge quality with a single-name hedge (CAT vs DE), the sector ETF (CAT vs XLI), a static
   basket regression and a 250-day rolling basket regression, window by window (formation 504 days -> 126 days).
2. Common-trend model - a VECTOR observation per day (p = 5):
       y_i,t = mu_i + lambda_i tau_t + m_i,t,   tau random walk,   m_i AR(1) with its own phi_i
   fitted by maximum likelihood on two years and filtered forward; m_i,t / sd(m_i) is each stock's deviation from
   the shared industrial trend.

The trading engine handles two-leg positions only, so the basket is evaluated as a hedge and as a signal, not traded.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from ..ssm.filter import kalman_filter
from ..ssm.mle import Param, fit, to_natural
from ..ssm.models import common_trend, dynamic_regression
from ..stats.ols import ols
from ..stats.ou import fit_ou
from ..stats.unitroot import engle_granger

TARGET, PEERS, SINGLE, ETF = "CAT", ["DE", "CMI", "PCAR", "URI"], "DE", "XLI"
ROOT = pathlib.Path(__file__).resolve().parents[3]


def load_logs(W: dict) -> pd.DataFrame:
    cols = [TARGET, *PEERS, ETF]
    return np.log(W["adjclose"][cols].dropna())


def kalman_basket(y: np.ndarray, X: np.ndarray, n_form: int, delta: float = 1e-3):
    """Dynamic multiple regression with q = delta * h for every coefficient, h = formation OLS residual variance."""
    Xc = X - X[0]
    r = ols(y[:n_form], Xc[:n_form], add_const=True)
    h = float(r.sigma2)
    k = X.shape[1] + 1
    mod = dynamic_regression(Xc, np.full(k, delta * h), h, intercept=True, a1=np.r_[y[0], np.zeros(k - 1)],
                             P1=np.eye(k) * 1e6)
    res = kalman_filter(mod, y, burn=k)
    w = res.a_filt[:, 1:]
    wsd = np.sqrt(np.stack([res.P_filt[:, i, i] for i in range(1, k)], axis=1))
    z = res.v[:, 0] / np.sqrt(res.F[:, 0, 0])
    return {"w": w, "w_sd": wsd, "z": z, "innov": res.v[:, 0], "F": res.F[:, 0, 0], "h": h}


def rolling_basket(y: np.ndarray, X: np.ndarray, window: int = 250) -> np.ndarray:
    """Weights of OLS on the window ENDING at t-1 (used to hedge day t)."""
    n, k = X.shape
    out = np.full((n, k), np.nan)
    for t in range(window + 1, n):
        r = ols(y[t - window - 1:t - 1], X[t - window - 1:t - 1], add_const=True)
        out[t] = r.params[1:]
    return out


def hedged_var(dy: np.ndarray, dX: np.ndarray, w_prev: np.ndarray) -> float:
    e = dy - np.sum(w_prev * dX, axis=1)
    e = e[np.isfinite(e)]
    return float(np.mean(e ** 2)) if len(e) else np.nan


def walk_forward(L: pd.DataFrame, form_len: int = 504, trade_len: int = 126, delta: float = 1e-3) -> pd.DataFrame:
    y_all = L[TARGET].to_numpy()
    X_all = L[PEERS].to_numpy()
    x1_all = L[SINGLE].to_numpy()
    xe_all = L[ETF].to_numpy()
    roll_all = rolling_basket(y_all, X_all, 250)
    rows = []
    t = form_len
    while t + 20 < len(L):
        te = min(len(L), t + trade_len)
        fs = t - form_len
        y, X = y_all[fs:te], X_all[fs:te]
        x1, xe = x1_all[fs:te], xe_all[fs:te]
        nf = form_len
        dy = np.diff(y)[nf - 1:]
        dX = np.diff(X, axis=0)[nf - 1:]
        d1 = np.diff(x1)[nf - 1:]
        de = np.diff(xe)[nf - 1:]
        b1 = ols(y[:nf], x1[:nf], add_const=True).params[1]
        be = ols(y[:nf], xe[:nf], add_const=True).params[1]
        bs = ols(y[:nf], X[:nf], add_const=True).params[1:]
        kb = kalman_basket(y, X, nf, delta)
        k1 = kalman_basket(y, x1[:, None], nf, delta)
        wk = kb["w"][nf - 1:-1]                       # weights known at t-1 hedge day t
        w1 = k1["w"][nf - 1:-1, 0]
        wr = roll_all[fs:te][nf:]
        eg1 = engle_granger(y[:nf], x1[:nf])
        egb = engle_granger(y[:nf], X[:nf])
        rows.append({
            "start": str(L.index[t].date()), "n": len(dy),
            "single_static": float(np.mean((dy - b1 * d1) ** 2)),
            "single_kalman": float(np.mean((dy - w1 * d1) ** 2)),
            "etf_static": float(np.mean((dy - be * de) ** 2)),
            "basket_static": hedged_var(dy, dX, np.tile(bs, (len(dy), 1))),
            "basket_rolling": hedged_var(dy, dX, wr),
            "basket_kalman": hedged_var(dy, dX, wk),
            "unhedged": float(np.mean(dy ** 2)),
            "eg_p_single": eg1.pvalue, "eg_p_basket": egb.pvalue,
        })
        t += trade_len
    return pd.DataFrame(rows)


def summarize_hedges(df: pd.DataFrame, ref: str = "single_static") -> pd.DataFrame:
    out = []
    for m in ["unhedged", "etf_static", "single_static", "single_kalman", "basket_static", "basket_rolling", "basket_kalman"]:
        r = df[m] / df[ref]
        lr = np.log(r[np.isfinite(r) & (r > 0)])
        out.append({"hedge": m, "median_var_ratio_vs_single_static": float(r.median()),
                    "share_better_than_single_static": float(np.mean(df[m] < df[ref])),
                    "t_log_ratio": float(lr.mean() / (lr.std(ddof=1) / np.sqrt(len(lr)))) if len(lr) > 2 and lr.std() > 0 else np.nan,
                    "median_daily_vol_bp": float(np.sqrt(df[m].median()) * 1e4)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ common trend
def fit_common_trend(Y: np.ndarray, maxiter: int = 400):
    """MLE of the common-trend model on Y (n x p, log prices). Normalisation: lambda_1 = 1 (CAT), and given the
    loadings the intercepts are profiled out as mu_i = mean(y_i - lambda_i y_1) (mu_1 = 0)."""
    n, p = Y.shape
    Y0 = Y - Y[0]
    lam0 = [float(ols(Y0[:, i], Y0[:, 0], add_const=True).params[1]) for i in range(1, p)]
    dv = np.var(np.diff(Y0, axis=0), axis=0)
    specs = ([Param(f"lambda_{i}", lam0[i - 1]) for i in range(1, p)]
             + [Param(f"phi_{i}", 0.97, "tanh") for i in range(p)]
             + [Param(f"q_{i}", float(dv[i]) * 0.3, "log") for i in range(p)]
             + [Param("q_trend", float(dv[0]) * 0.7, "log")])

    def build(theta):
        lam = np.r_[1.0, theta[:p - 1]]
        phi = theta[p - 1:2 * p - 1]
        q = theta[2 * p - 1:3 * p - 1]
        qt = theta[-1]
        mu = np.array([np.mean(Y0[:, i] - lam[i] * Y0[:, 0]) for i in range(p)])
        mu[0] = 0.0
        return common_trend(p, loadings=lam, mu=mu, phi=phi, q_trend=qt, q_idio=q, h=1e-8, trend0=0.0, P_trend0=1e2)

    def nll(u):
        theta = to_natural(u, specs)
        if np.any(np.abs(theta[p - 1:2 * p - 1]) >= 0.9995):
            return np.inf
        try:
            return -kalman_filter(build(theta), Y0).loglik
        except (np.linalg.LinAlgError, ValueError):
            return np.inf

    res = fit(nll, specs, n * p, maxiter=maxiter, hessian=False)
    return res, build(res.params), Y[0]


def run(out_dir=None, form_len: int = 504) -> dict:
    from .case_studies import clean, load_wide

    W = load_wide()
    L = load_logs(W)
    wf = walk_forward(L, form_len)
    summ = summarize_hedges(wf)
    # full-sample Kalman basket weights (h from the first form_len days), weekly for the terminal
    y, X = L[TARGET].to_numpy(), L[PEERS].to_numpy()
    kb = kalman_basket(y, X, form_len)
    wk = pd.Series(np.arange(len(L)), index=L.index).resample("W-FRI").last().dropna().astype(int).to_numpy()
    wk = wk[wk >= form_len]
    weights = {"dates": [str(L.index[i].date()) for i in wk],
               "w": {p: np.round(kb["w"][wk, j], 4).tolist() for j, p in enumerate(PEERS)},
               "w_sd": {p: np.round(kb["w_sd"][wk, j], 4).tolist() for j, p in enumerate(PEERS)}}
    last = slice(len(L) - 756, None)
    spread = {"dates": [str(d.date()) for d in L.index[last]], "z": np.round(kb["z"][last], 3).tolist(),
              "band": np.round(2 * np.sqrt(kb["F"][last]), 5).tolist()}
    # common-trend model: fit on the two years before the last year, filter the last year forward
    n = len(L)
    cols = [TARGET, *PEERS]
    Yfit = L[cols].to_numpy()[n - 252 - form_len:n - 252]
    res, mod, y0 = fit_common_trend(Yfit)
    Yall = L[cols].to_numpy()[n - 252 - form_len:] - Yfit[0]
    f = kalman_filter(mod, Yall)
    p = len(cols)
    lam = np.r_[1.0, res.params[:p - 1]]
    phi = res.params[p - 1:2 * p - 1]
    q = res.params[2 * p - 1:3 * p - 1]
    sd_m = np.sqrt(q / (1 - phi ** 2))
    m_filt = f.a_filt[:, 1:]
    z_m = m_filt / sd_m
    tail = slice(form_len, None)
    ct = {"fit_window": [str(L.index[n - 252 - form_len].date()), str(L.index[n - 253].date())],
          "loglik": res.loglik, "converged": res.converged,
          "assets": [{"ticker": c, "loading": float(lam[i]), "phi": float(phi[i]),
                      "half_life": float(-np.log(2) / np.log(phi[i])) if 0 < phi[i] < 1 else None,
                      "sd_deviation": float(sd_m[i]), "z_now": float(z_m[-1, i])} for i, c in enumerate(cols)],
          "dates": [str(d.date()) for d in L.index[n - 252:]],
          "z": {c: np.round(z_m[tail, i], 3).tolist() for i, c in enumerate(cols)},
          "trend_sd_daily": float(np.sqrt(res.params[-1]))}
    sp_ou = fit_ou(kb["innov"][form_len:])
    out = {"id": "CAT/BASKET", "kind": "basket", "group": "Industrials", "y": TARGET, "peers": PEERS,
           "note": ("CAT against Deere, Cummins, PACCAR and United Rentals: multivariate state-space models on real "
                    "data, evaluated as hedges and signals (not traded: the backtester handles two-leg positions)."),
           "start": str(L.index[0].date()), "end": str(L.index[-1].date()),
           "hedge_windows": json.loads(wf.to_json(orient="records")),
           "hedge_summary": json.loads(summ.to_json(orient="records")),
           "eg": {"share_p_below_5pct_single": float(np.mean(wf["eg_p_single"] < 0.05)),
                  "share_p_below_5pct_basket": float(np.mean(wf["eg_p_basket"] < 0.05)),
                  "median_p_single": float(wf["eg_p_single"].median()), "median_p_basket": float(wf["eg_p_basket"].median())},
           "kalman_weights": weights, "kalman_spread": spread, "innovation_phi": sp_ou.phi,
           "common_trend": ct}
    out_dir = pathlib.Path(out_dir) if out_dir else ROOT / "results" / "cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "CAT_BASKET.json").write_text(json.dumps(clean(out), allow_nan=False), encoding="utf-8")
    tables = ROOT / "exports" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summ.to_csv(tables / "case_cat_basket_hedges.csv", index=False)
    pd.DataFrame(ct["assets"]).to_csv(tables / "case_cat_basket_common_trend.csv", index=False)
    return out
