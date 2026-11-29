"""Least squares from scratch: OLS (QR), Newey-West errors, O(n) rolling OLS and recursive least squares.

OLS: beta_hat = argmin ||y - X b||^2. Solving the normal equations X'X b = X'y squares the condition number of X;
the QR route (X = QR, R upper triangular) solves R b = Q'y instead and keeps the original conditioning.

Rolling OLS of y on [1, x] over the last L observations has the closed form
    beta_t = Cov_L(x, y) / Var_L(x),   alpha_t = mean_L(y) - beta_t mean_L(x)
and the window sums S_x, S_y, S_xx, S_xy, S_yy can be updated in O(1) per step with cumulative sums. Values are
shifted by a constant (the first observation) before summing so that large levels do not cancel catastrophically.

Recursive least squares (RLS) re-estimates OLS each time one observation arrives (Sherman-Morrison update of
(X'X)^{-1}). Its standardised one-step forecast errors are the *recursive residuals* of Brown, Durbin & Evans
(1975),  w_t = (y_t - x_t' b_{t-1}) / sqrt(1 + x_t' (X_{t-1}'X_{t-1})^{-1} x_t),  which are iid N(0, sigma^2) under
a stable relationship. RLS is exactly the Kalman filter with zero process noise (Q = 0) and a diffuse prior.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OLSResult:
    params: np.ndarray
    resid: np.ndarray
    sigma2: float
    cov: np.ndarray
    se: np.ndarray
    tvalues: np.ndarray
    rsquared: float
    nobs: int
    ssr: float
    llf: float
    se_hac: np.ndarray | None = None

    @property
    def aic(self) -> float:
        return -2.0 * self.llf + 2.0 * len(self.params)

    @property
    def bic(self) -> float:
        return -2.0 * self.llf + np.log(self.nobs) * len(self.params)


def newey_west_cov(X: np.ndarray, resid: np.ndarray, lags: int | None = None) -> np.ndarray:
    """HAC covariance of OLS coefficients with Bartlett weights w_j = 1 - j/(L+1)."""
    n, k = X.shape
    if lags is None:
        lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    u = X * resid[:, None]
    S = u.T @ u
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1.0)
        G = u[j:].T @ u[:-j]
        S += w * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    return XtX_inv @ S @ XtX_inv


def ols(y, X, *, add_const: bool = False, hac_lags: int | None | str = None) -> OLSResult:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if add_const:
        X = np.column_stack([np.ones(len(X)), X])
    n, k = X.shape
    Q, R = np.linalg.qr(X, mode="reduced")
    params = np.linalg.solve(R, Q.T @ y)
    resid = y - X @ params
    ssr = float(resid @ resid)
    sigma2 = ssr / (n - k)
    Rinv = np.linalg.inv(R)
    cov = sigma2 * (Rinv @ Rinv.T)
    se = np.sqrt(np.diag(cov))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ssr / tss if tss > 0 else np.nan
    llf = -0.5 * n * (np.log(2.0 * np.pi) + np.log(ssr / n) + 1.0)
    se_hac = None
    if hac_lags is not None:
        lags = None if hac_lags == "auto" else int(hac_lags)
        se_hac = np.sqrt(np.diag(newey_west_cov(X, resid, lags)))
    return OLSResult(params, resid, sigma2, cov, se, params / se, r2, n, ssr, llf, se_hac)


def simple_ols(y, x):
    """OLS of y on [1, x] ignoring rows with NaN. Returns (alpha, beta, resid_sd, n)."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x)
    r = ols(y[ok], x[ok], add_const=True)
    return float(r.params[0]), float(r.params[1]), float(np.sqrt(r.sigma2)), int(ok.sum())


def rolling_ols(y, x, window: int, min_periods: int | None = None):
    """Rolling OLS of y on [1, x] over trailing windows that END at t (inclusive): uses data <= t only.

    Returns dict of arrays: alpha, beta, resid_sd (in-window residual s.d., ddof = 2), n.
    Windows containing NaN use only their finite rows; fewer than ``min_periods`` finite rows -> NaN.
    """
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    n = len(y)
    mp = window if min_periods is None else min_periods
    ok = np.isfinite(y) & np.isfinite(x)
    i0 = np.flatnonzero(ok)
    cy, cx = (float(y[i0[0]]), float(x[i0[0]])) if len(i0) else (0.0, 0.0)
    yy = np.where(ok, y - cy, 0.0)
    xx = np.where(ok, x - cx, 0.0)
    w = ok.astype(float)

    def csum(a):
        return np.concatenate([[0.0], np.cumsum(a)])

    C = {k: csum(v) for k, v in {"n": w, "x": xx, "y": yy, "xx": xx * xx, "xy": xx * yy, "yy": yy * yy}.items()}
    hi = np.arange(1, n + 1)
    lo = np.maximum(0, hi - window)
    S = {k: v[hi] - v[lo] for k, v in C.items()}
    m = S["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = S["x"] / m, S["y"] / m
        sxx = S["xx"] - m * mx * mx
        sxy = S["xy"] - m * mx * my
        syy = S["yy"] - m * my * my
        beta = sxy / sxx
        alpha_c = my - beta * mx
        ssr = np.maximum(syy - beta * sxy, 0.0)
        resid_sd = np.sqrt(ssr / (m - 2))
    bad = (m < mp) | ~(sxx > 1e-14 * np.maximum(1.0, S["xx"]))
    alpha = alpha_c + cy - beta * cx
    for a in (alpha, beta, resid_sd):
        a[bad] = np.nan
    return {"alpha": alpha, "beta": beta, "resid_sd": resid_sd, "n": m}


def rolling_ols_naive(y, x, window: int):
    """Reference implementation (one OLS per window) used by the tests."""
    n = len(y)
    out = np.full((n, 3), np.nan)
    for t in range(window - 1, n):
        a, b, s, _ = simple_ols(y[t - window + 1:t + 1], x[t - window + 1:t + 1])
        out[t] = (a, b, s)
    return out


@dataclass
class RLSResult:
    beta: np.ndarray       # (n, k) coefficients using data <= t (NaN for t < k-1)
    rec_resid: np.ndarray  # (n,) recursive residuals w_t (NaN for the first k observations)
    k: int


def recursive_ls(y, X, *, add_const: bool = True) -> RLSResult:
    """Exact RLS: OLS on the first k observations, then Sherman-Morrison updates."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if add_const:
        X = np.column_stack([np.ones(len(X)), X - X[0]])  # centred regressor: same fit, better conditioning
    n, k = X.shape
    beta = np.full((n, k), np.nan)
    w = np.full(n, np.nan)
    Xk, yk = X[:k], y[:k]
    M = np.linalg.inv(Xk.T @ Xk)
    b = np.linalg.solve(Xk, yk) if np.linalg.matrix_rank(Xk) == k else M @ Xk.T @ yk
    beta[k - 1] = b
    for t in range(k, n):
        xt = X[t]
        Mx = M @ xt
        f = 1.0 + float(xt @ Mx)
        e = y[t] - float(xt @ b)
        w[t] = e / np.sqrt(f)
        b = b + Mx * (e / f)
        M = M - np.outer(Mx, Mx) / f
        beta[t] = b
    return RLSResult(beta, w, k)
