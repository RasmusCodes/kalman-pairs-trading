"""Performance statistics and their uncertainty.

* Sharpe ratio SR = mean / sd * sqrt(252) of daily excess returns.
* Its standard error (Lo 2002; Mertens 2002 for non-normal returns): Var(SR_daily) ~ (1 - g3 SR + (g4 - 1)/4 SR^2) / T.
* Comparing two strategies on the SAME days: the difference of Sharpe ratios is tested with a stationary bootstrap
  (Politis & Romano 1994) that resamples blocks of days jointly, preserving cross-correlation and autocorrelation.
* Mean differences use a Newey-West (HAC) t-statistic.
* Multiple testing: Holm (family-wise error) and Benjamini-Hochberg (false discovery rate).
* Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) for the best of N tried configurations.
* Diebold-Mariano test of equal forecast accuracy (used for hedge-ratio forecast comparisons).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

ANN = 252.0


def sharpe(r, ann: float = ANN) -> float:
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(ann)) if sd > 0 else float("nan")


def sharpe_se(r, ann: float = ANN) -> float:
    """Mertens (2002) standard error of the annualised Sharpe ratio."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    var = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr) / T
    return float(np.sqrt(max(var, 0.0)) * np.sqrt(ann))


def newey_west_tstat(d, lags: int | None = None) -> dict:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    T = len(d)
    if lags is None:
        lags = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))
    u = d - d.mean()
    s = float(u @ u) / T
    for j in range(1, lags + 1):
        s += 2.0 * (1.0 - j / (lags + 1.0)) * float(u[j:] @ u[:-j]) / T
    se = np.sqrt(s / T)
    t = d.mean() / se if se > 0 else float("nan")
    return {"mean": float(d.mean()), "se": float(se), "t": float(t), "pvalue": float(2 * stats.norm.sf(abs(t))),
            "lags": lags}


def stationary_bootstrap_indices(T: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / mean_block
    idx = np.empty(T, dtype=int)
    idx[0] = rng.integers(T)
    starts = rng.random(T) < p
    jumps = rng.integers(T, size=T)
    for t in range(1, T):
        idx[t] = jumps[t] if starts[t] else (idx[t - 1] + 1) % T
    return idx


def sharpe_diff_test(r1, r2, *, B: int = 2000, mean_block: float = 10.0, seed: int = 7, ann: float = ANN) -> dict:
    """Two-sided test of SR(r1) = SR(r2) on aligned daily returns (stationary bootstrap, centred)."""
    r1 = np.asarray(r1, float)
    r2 = np.asarray(r2, float)
    ok = np.isfinite(r1) & np.isfinite(r2)
    r1, r2 = r1[ok], r2[ok]
    T = len(r1)
    d0 = sharpe(r1, ann) - sharpe(r2, ann)
    rng = np.random.default_rng(seed)
    ds = np.empty(B)
    for b in range(B):
        i = stationary_bootstrap_indices(T, mean_block, rng)
        ds[b] = sharpe(r1[i], ann) - sharpe(r2[i], ann)
    p = float(np.mean(np.abs(ds - ds.mean()) >= abs(d0)))
    lo, hi = np.quantile(ds, [0.025, 0.975])
    return {"diff": float(d0), "pvalue": p, "ci95": [float(lo), float(hi)], "B": B, "T": T,
            "corr": float(np.corrcoef(r1, r2)[0, 1]) if T > 2 else float("nan")}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def benjamini_hochberg(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    run = 1.0
    for rank_from_top, i in enumerate(order):
        rank = m - rank_from_top
        run = min(run, p[i] * m / rank)
        adj[i] = run
    return adj


def deflated_sharpe(sr_daily: float, T: int, n_trials: int, var_trials: float, skew: float = 0.0,
                    kurt: float = 3.0) -> dict:
    """Probability that the true (daily) Sharpe exceeds the expected maximum of n_trials unskilled strategies."""
    g = 0.5772156649
    if n_trials > 1:
        sr0 = np.sqrt(var_trials) * ((1 - g) * stats.norm.ppf(1 - 1.0 / n_trials)
                                     + g * stats.norm.ppf(1 - 1.0 / (n_trials * np.e)))
    else:
        sr0 = 0.0
    den = np.sqrt(max(1e-12, 1 - skew * sr_daily + (kurt - 1) / 4.0 * sr_daily ** 2))
    psr = stats.norm.cdf((sr_daily - sr0) * np.sqrt(T - 1) / den)
    return {"sr0_daily": float(sr0), "dsr": float(psr)}


def diebold_mariano(e1, e2, h: int = 1, loss: str = "mse") -> dict:
    """H0: equal expected loss. Negative statistic: model 1 has the smaller loss."""
    e1 = np.asarray(e1, float)
    e2 = np.asarray(e2, float)
    ok = np.isfinite(e1) & np.isfinite(e2)
    if loss == "mse":
        d = e1[ok] ** 2 - e2[ok] ** 2
    else:
        d = np.abs(e1[ok]) - np.abs(e2[ok])
    r = newey_west_tstat(d, lags=max(h - 1, int(np.floor(4.0 * (len(d) / 100.0) ** (2.0 / 9.0)))))
    return {"stat": r["t"], "pvalue": r["pvalue"], "mean_loss_diff": r["mean"], "n": int(ok.sum())}


def max_drawdown(equity) -> float:
    e = np.asarray(equity, float)
    peak = np.maximum.accumulate(e)
    return float(np.min(e / peak - 1.0))
