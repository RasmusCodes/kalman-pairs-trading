"""Structural-break detection.

Offline (does a sample contain a break?)
* CUSUM (Brown, Durbin & Evans 1975): W_r = sum_{t<=r} w_t / sigma_hat over recursive residuals. Under a stable
  relationship W_r behaves like a Brownian motion; it crosses  +/- a [sqrt(n-k) + 2 (r-k)/sqrt(n-k)]  with
  probability alpha (a = 0.850, 0.948, 1.143 for 10%, 5%, 1%). Sensitive to shifts in the MEAN of the forecast errors.
* CUSUM of squares: S_r = sum_{t<=r} w_t^2 / sum_t w_t^2 should rise along the diagonal (r-k)/(n-k); bounds
  +/- c0 with c0 from Edgerton & Wells (1994). Sensitive to changes in VARIANCE.
* sup-F / QLR (Andrews 1993): the largest Chow F statistic over break dates in the trimmed middle of the sample.
  Its null distribution is sup_pi |B(pi)|^2 / (pi (1-pi)) for a Brownian bridge B; critical values are simulated.
* PELT (Killick, Fearnhead & Eckley 2012): exact minimisation of  sum of segment costs + beta * (#changes)
  for changes in mean and variance, with pruning; ``optimal_partition`` is the O(n^2) reference.

Online (has the relationship broken NOW?)
* Page's CUSUM on standardised Kalman innovations: S+_t = max(0, S+_{t-1} + e_t - k), S-_t likewise; alarm when
  either exceeds h. (k, h) trade detection delay against the false-alarm rate (average run length, ARL0).
* Hedge-ratio instability: the filtered hedge ratio leaves a band around the formation estimate for several days.
* Rolling Engle-Granger: cointegration evidence on a trailing window disappears.

A filter with process noise adapts to a break, so its innovations soon look normal again: the alarm must fire
during the transient. A zero-process-noise filter (RLS) never adapts, so the break shows as a persistent bias.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .ols import ols, recursive_ls
from .unitroot import engle_granger

BDE_A = {0.10: 0.850, 0.05: 0.948, 0.01: 1.143}
# Edgerton & Wells (1994) CUSUM-of-squares approximation, columns alpha/2 = 0.1, 0.05, 0.025, 0.01, 0.005
EW_SCALARS = np.array([[1.0729830, 1.2238734, 1.3581015, 1.5174271, 1.6276236],
                       [-0.6698868, -0.6700069, -0.6701218, -0.6702672, -0.6703724],
                       [-0.5816458, -0.7351697, -0.8858694, -1.0847745, -1.2365861]])


@dataclass
class CusumResult:
    path: np.ndarray        # statistic at each t (NaN before k)
    lower: np.ndarray
    upper: np.ndarray
    reject: bool
    first_cross: int | None
    alpha: float


def cusum(y, X, alpha: float = 0.05, add_const: bool = True) -> CusumResult:
    rls = recursive_ls(y, X, add_const=add_const)
    w = rls.rec_resid
    k = rls.k
    n = len(w)
    ww = w[k:]
    sig = float(np.std(ww, ddof=1))
    W = np.full(n, np.nan)
    W[k:] = np.cumsum(ww) / sig
    a = BDE_A[alpha]
    r = np.arange(n, dtype=float)
    tmp = np.sqrt(n - k)
    upper = a * tmp + 2.0 * a * (r + 1 - k) / tmp   # r + 1 - k residuals are in the sum at 0-based index r
    upper[:k] = np.nan
    cross = np.flatnonzero(np.abs(W[k:]) > upper[k:])
    return CusumResult(W, -upper, upper, bool(len(cross)), int(cross[0] + k) if len(cross) else None, alpha)


def cusum_squares(y, X, alpha: float = 0.05, add_const: bool = True) -> CusumResult:
    rls = recursive_ls(y, X, add_const=add_const)
    w = rls.rec_resid
    k = rls.k
    n = len(w)
    w2 = w[k:] ** 2
    S = np.full(n, np.nan)
    S[k:] = np.cumsum(w2) / np.sum(w2)
    m = 0.5 * (n - k) - 1
    ix = [0.1, 0.05, 0.025, 0.01, 0.005].index(alpha / 2)
    sc = EW_SCALARS[:, ix]
    c0 = sc[0] / m ** 0.5 + sc[1] / m + sc[2] / m ** 1.5
    line = (np.arange(n, dtype=float) + 1 - k) / (n - k)
    lower, upper = line - c0, line + c0
    lower[:k] = upper[:k] = np.nan
    cross = np.flatnonzero((S[k:] > upper[k:]) | (S[k:] < lower[k:]))
    return CusumResult(S, lower, upper, bool(len(cross)), int(cross[0] + k) if len(cross) else None, alpha)


# ---------------------------------------------------------------------------------------------- sup-F (Andrews)
@lru_cache(maxsize=16)
def _supf_null(k: int, trim: float, reps: int = 4000, grid: int = 1000, seed: int = 20261127) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.standard_normal((reps, grid, k)) / np.sqrt(grid)
    W = np.cumsum(steps, axis=1)
    pi = np.arange(1, grid + 1) / grid
    B = W - pi[None, :, None] * W[:, -1:, :]
    sel = (pi >= trim) & (pi <= 1 - trim)
    stat = np.sum(B[:, sel, :] ** 2, axis=2) / (pi[sel] * (1 - pi[sel]))[None, :]
    return np.sort(stat.max(axis=1))


def sup_f(y, X, trim: float = 0.15, add_const: bool = True) -> dict:
    """Andrews' sup-Wald (k x Chow F) test for one break in all regression coefficients at an unknown date."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if add_const:
        X = np.column_stack([np.ones(len(X)), X - X[0]])
    n, k = X.shape
    ssr_r = ols(y, X).ssr
    lo, hi = int(np.floor(trim * n)), int(np.ceil((1 - trim) * n))
    best, tau, path = -np.inf, None, np.full(n, np.nan)
    for t in range(max(lo, k + 1), min(hi, n - k - 1)):
        s1 = ols(y[:t], X[:t]).ssr
        s2 = ols(y[t:], X[t:]).ssr
        F = ((ssr_r - s1 - s2) / k) / ((s1 + s2) / (n - 2 * k))
        path[t] = k * F
        if k * F > best:
            best, tau = k * F, t
    null = _supf_null(k, trim)
    p = float(np.mean(null >= best))
    crit = {lvl: float(np.quantile(null, 1 - lvl)) for lvl in (0.10, 0.05, 0.01)}
    return {"stat": float(best), "break_index": tau, "pvalue": p, "crit": crit, "path": path}


# --------------------------------------------------------------------------------------------------- PELT
def _seg_cost_factory(x: np.ndarray, min_var: float):
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])

    def cost(s: int, e: int) -> float:
        """Twice the Gaussian negative log-likelihood (constants dropped) of x[s:e] with its own mean and var."""
        m = e - s
        mu = (c1[e] - c1[s]) / m
        var = max((c2[e] - c2[s]) / m - mu * mu, min_var)
        return m * np.log(var)

    return cost


def pelt(x, penalty: float | None = None, min_size: int = 5) -> list[int]:
    """Change points (segment START indices, excluding 0) for changes in mean and variance."""
    x = np.asarray(x, float)
    n = len(x)
    if penalty is None:
        penalty = 3.0 * np.log(n)
    min_var = max(1e-12, 1e-8 * float(np.var(x)))
    cost = _seg_cost_factory(x, min_var)
    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(n + 1, dtype=int)
    cands = [0]
    for t in range(min_size, n + 1):
        vals = [(F[s] + cost(s, t) + penalty, s) for s in cands if t - s >= min_size]
        if vals:
            F[t], last[t] = min(vals)
        # prune: keep s if F[s] + cost(s, t) <= F[t] (K = 0 for this cost)
        cands = [s for s in cands if t - s < min_size or F[s] + cost(s, t) <= F[t]]
        if t - min_size + 1 >= min_size:
            cands.append(t - min_size + 1)
    cps = []
    t = n
    while t > 0:
        s = int(last[t])
        if s > 0:
            cps.append(s)
        t = s
    return sorted(cps)


def optimal_partition(x, penalty: float | None = None, min_size: int = 5) -> list[int]:
    """Exact O(n^2) dynamic programme (no pruning); PELT must return the same segmentation."""
    x = np.asarray(x, float)
    n = len(x)
    if penalty is None:
        penalty = 3.0 * np.log(n)
    cost = _seg_cost_factory(x, max(1e-12, 1e-8 * float(np.var(x))))
    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(n + 1, dtype=int)
    for t in range(min_size, n + 1):
        best = (np.inf, 0)
        for s in range(0, t - min_size + 1):
            if s != 0 and s < min_size:
                continue
            if np.isfinite(F[s]):
                v = F[s] + cost(s, t) + penalty
                if v < best[0]:
                    best = (v, s)
        F[t], last[t] = best
    cps, t = [], n
    while t > 0:
        s = int(last[t])
        if s > 0:
            cps.append(s)
        t = s
    return sorted(cps)


def binary_segmentation(x, penalty: float | None = None, min_size: int = 5, max_cp: int = 10) -> list[int]:
    x = np.asarray(x, float)
    n = len(x)
    if penalty is None:
        penalty = 3.0 * np.log(n)
    cost = _seg_cost_factory(x, max(1e-12, 1e-8 * float(np.var(x))))
    cps: list[int] = []

    def split(s, e):
        if len(cps) >= max_cp or e - s < 2 * min_size:
            return
        whole = cost(s, e)
        best = (0.0, None)
        for t in range(s + min_size, e - min_size + 1):
            gain = whole - cost(s, t) - cost(t, e)
            if gain > best[0]:
                best = (gain, t)
        if best[1] is not None and best[0] > penalty:
            cps.append(best[1])
            split(s, best[1])
            split(best[1], e)

    split(0, n)
    return sorted(cps)


# ------------------------------------------------------------------------------------------- online monitors
@dataclass
class PageCusum:
    s_pos: np.ndarray
    s_neg: np.ndarray
    alarms: np.ndarray     # indices where an alarm fires (statistics reset after each alarm)


def page_cusum(z, k: float = 0.5, h: float = 5.0, reset: bool = True) -> PageCusum:
    z = np.asarray(z, float)
    n = len(z)
    sp = np.zeros(n)
    sn = np.zeros(n)
    a, b = 0.0, 0.0
    alarms = []
    for t in range(n):
        zt = z[t]
        if np.isfinite(zt):
            a = max(0.0, a + zt - k)
            b = max(0.0, b - zt - k)
        sp[t], sn[t] = a, b
        if a > h or b > h:
            alarms.append(t)
            if reset:
                a = b = 0.0
    return PageCusum(sp, sn, np.asarray(alarms, dtype=int))


def page_cusum_arl0(k: float, h: float, n: int = 20000, reps: int = 200, seed: int = 1) -> float:
    """Average run length to a false alarm under iid N(0,1) innovations (Monte Carlo)."""
    rng = np.random.default_rng(seed)
    alarms = 0
    for _ in range(reps):
        alarms += len(page_cusum(rng.standard_normal(n), k, h).alarms)
    return reps * n / max(alarms, 1)


def calibrate_page_h(k: float = 0.5, arl0: float = 500.0, lo: float = 1.0, hi: float = 15.0) -> float:
    """Threshold h giving the requested in-control ARL (bisection on the Monte Carlo ARL)."""
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if page_cusum_arl0(k, mid, n=5000, reps=80) < arl0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def instability_alerts(beta, beta_sd, beta_ref: float, beta_ref_se: float, z: float = 3.0,
                       persist: int = 5) -> np.ndarray:
    """Boolean alert series: |beta_t - beta_ref| / sqrt(sd_t^2 + se_ref^2) > z on ``persist`` consecutive days."""
    beta = np.asarray(beta, float)
    sd = np.asarray(beta_sd, float)
    dev = np.abs(beta - beta_ref) / np.sqrt(sd ** 2 + beta_ref_se ** 2)
    hit = np.nan_to_num(dev, nan=0.0) > z
    run = np.zeros(len(hit), int)
    c = 0
    for i, v in enumerate(hit):
        c = c + 1 if v else 0
        run[i] = c
    return run >= persist


def rolling_engle_granger(y, x, window: int = 252, step: int = 21) -> dict:
    """Engle-Granger p-values on trailing windows ending at t (evaluated every ``step`` days, carried forward)."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    n = len(y)
    p = np.full(n, np.nan)
    stat = np.full(n, np.nan)
    last = (np.nan, np.nan)
    for t in range(n):
        if t >= window - 1 and (t - window + 1) % step == 0:
            yy, xx = y[t - window + 1:t + 1], x[t - window + 1:t + 1]
            if np.isfinite(yy).sum() > window * 0.9:
                r = engle_granger(yy, xx, maxlag=1, autolag=None)
                last = (r.stat, r.pvalue)
        stat[t], p[t] = last
    return {"stat": stat, "pvalue": p}
