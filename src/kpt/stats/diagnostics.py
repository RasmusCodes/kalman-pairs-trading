"""Residual diagnostics for filter innovations and spreads.

If a state-space model is correctly specified, its standardised innovations e_t = v_t / sqrt(F_t) are iid N(0, 1).
Each test below checks one implication:
    Ljung-Box      no autocorrelation        Q = n(n+2) sum_{k<=L} r_k^2 / (n-k)  ~ chi2(L)
    Jarque-Bera    normality                 JB = n/6 [S^2 + (K-3)^2 / 4]        ~ chi2(2)
    ARCH-LM        no volatility clustering  n R^2 of e_t^2 on its own lags      ~ chi2(L)
    variance ratio random walk vs mean reversion: VR(q) = Var(q-period change) / (q Var(1-period change))
    PIT            Phi(e_t) ~ Uniform(0,1) (Kolmogorov-Smirnov)
    variance       mean(e_t^2) ~ 1: below 1 the model over-states uncertainty, above 1 it under-states it
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .ols import ols


def acf(x, nlags: int = 20) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    d = x - x.mean()
    c0 = float(d @ d) / len(d)
    return np.array([1.0] + [float(d[k:] @ d[:-k]) / len(d) / c0 for k in range(1, nlags + 1)])


def ljung_box(x, lags: int = 10, dof: int = 0) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    r = acf(x, lags)[1:]
    q = n * (n + 2) * float(np.sum(r ** 2 / (n - np.arange(1, lags + 1))))
    return {"stat": q, "pvalue": float(stats.chi2.sf(q, lags - dof)), "lags": lags}


def jarque_bera(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    d = x - x.mean()
    m2 = float(np.mean(d ** 2))
    S = float(np.mean(d ** 3)) / m2 ** 1.5
    K = float(np.mean(d ** 4)) / m2 ** 2
    jb = n / 6.0 * (S ** 2 + (K - 3.0) ** 2 / 4.0)
    return {"stat": jb, "pvalue": float(stats.chi2.sf(jb, 2)), "skew": S, "kurtosis": K}


def arch_lm(x, nlags: int = 5) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    e2 = x ** 2          # residuals are mean zero by construction; not demeaned (Engle 1982, as statsmodels)
    Y = e2[nlags:]
    X = np.column_stack([e2[nlags - i:len(e2) - i] for i in range(1, nlags + 1)])
    r = ols(Y, X, add_const=True)
    lm = len(Y) * r.rsquared
    return {"stat": float(lm), "pvalue": float(stats.chi2.sf(lm, nlags)), "lags": nlags}


def variance_ratio(levels, q: int = 5) -> dict:
    """Lo-MacKinlay variance ratio of a level series (homoskedastic z). VR < 1: mean reversion."""
    p = np.asarray(levels, float)
    p = p[np.isfinite(p)]
    r1 = np.diff(p)
    n = len(r1)
    mu = r1.mean()
    var1 = float(np.sum((r1 - mu) ** 2)) / (n - 1)
    rq = p[q:] - p[:-q]
    m = q * (n - q + 1) * (1.0 - q / n)
    varq = float(np.sum((rq - q * mu) ** 2)) / m
    vr = varq / var1
    z = (vr - 1.0) / np.sqrt(2.0 * (2 * q - 1) * (q - 1) / (3.0 * q * n))
    return {"vr": vr, "z": float(z), "pvalue": float(2 * stats.norm.sf(abs(z))), "q": q}


def pit_ks(std_innov) -> dict:
    z = np.asarray(std_innov, float)
    z = z[np.isfinite(z)]
    u = np.sort(stats.norm.cdf(z))
    n = len(u)
    i = np.arange(1, n + 1)
    D = float(max(np.max(i / n - u), np.max(u - (i - 1) / n)))
    return {"stat": D, "pvalue": float(stats.kstwo.sf(D, n)), "n": n}


def innovation_report(std_innov, lags: int = 10) -> dict:
    z = np.asarray(std_innov, float)
    z = z[np.isfinite(z)]
    return {
        "n": int(len(z)),
        "mean": float(z.mean()),
        "variance": float(np.mean(z ** 2)),
        "ljung_box": ljung_box(z, lags),
        "ljung_box_sq": ljung_box(z ** 2, lags),
        "jarque_bera": jarque_bera(z),
        "arch_lm": arch_lm(z, 5),
        "pit_ks": pit_ks(z),
        "acf": acf(z, 20).tolist(),
    }
