"""Augmented Dickey-Fuller and Engle-Granger tests, from scratch.

ADF regression (regression='c'):
    dy_t = a + rho y_{t-1} + sum_{i=1}^{p} g_i dy_{t-i} + e_t,        H0: rho = 0 (unit root), H1: rho < 0
The test statistic is the ordinary t-ratio of rho, but under H0 it does NOT have a Student-t distribution (y_{t-1}
is non-stationary); its distribution is a functional of Brownian motion. p-values therefore come from MacKinnon's
(1994) response surfaces and critical values from MacKinnon (2010); the coefficient tables below are copied from
those papers (as also used by statsmodels).

Lag length p: chosen by AIC (or BIC) over 0..maxlag on a COMMON sample (the last n - maxlag - 1 differences), so the
criteria are comparable; the chosen model is then re-estimated on all observations available for that lag.
maxlag defaults to ceil(12 (n/100)^(1/4)) (Schwert 1989).

Engle-Granger (two-step): (1) OLS y_t = a + b x_t + u_t; (2) ADF without constant on u_hat. Because b is estimated to
make u_hat as stationary-looking as possible, the residual test needs DIFFERENT (more negative) critical values
that depend on the number of variables N: MacKinnon's tables for N = 2, 3, ...
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .ols import ols

# ---- MacKinnon (1994) p-value response surfaces, rows N = 1..6 ------------------------------------------------
TAU_STAR = {"n": [-1.04, -1.53, -2.68, -3.09, -3.07, -3.77],
            "c": [-1.61, -2.62, -3.13, -3.47, -3.78, -3.93],
            "ct": [-2.89, -3.19, -3.50, -3.65, -3.80, -4.36]}
TAU_MIN = {"n": [-19.04, -19.62, -21.21, -23.25, -21.63, -25.74],
           "c": [-18.83, -18.86, -23.48, -28.07, -25.96, -23.27],
           "ct": [-16.18, -21.15, -25.37, -26.63, -26.53, -26.18]}
TAU_MAX = {"n": [np.inf, 1.51, 0.86, 0.88, 1.05, 1.24],
           "c": [2.74, 0.92, 0.55, 0.61, 0.79, 1.0],
           "ct": [0.7, 0.63, 0.71, 0.93, 1.19, 1.42]}
TAU_SMALLP = {
    "n": [[0.6344, 1.2378, 0.032496], [1.9129, 1.3857, 0.035322], [2.7648, 1.4502, 0.034186],
          [3.4336, 1.4835, 0.0319], [4.0999, 1.5533, 0.0359], [4.5388, 1.5344, 0.029807]],
    "c": [[2.1659, 1.4412, 0.038269], [2.92, 1.5012, 0.039796], [3.4699, 1.4856, 0.03164],
          [3.9673, 1.4777, 0.026315], [4.5509, 1.5338, 0.029545], [5.1399, 1.6036, 0.034445]],
    "ct": [[3.2512, 1.6047, 0.049588], [3.6646, 1.5419, 0.036448], [4.0983, 1.5173, 0.029898],
           [4.5844, 1.5338, 0.028796], [5.0722, 1.5634, 0.029472], [5.53, 1.5914, 0.030392]],
}
TAU_LARGEP = {
    "n": [[0.4797, 0.93557, -0.06999, 0.033066], [1.5578, 0.8558, -0.2083, -0.033549],
          [2.2268, 0.68093, -0.32362, -0.054448], [2.7654, 0.64502, -0.30811, -0.044946],
          [3.2684, 0.68051, -0.26778, -0.034972], [3.7268, 0.7167, -0.23648, -0.028288]],
    "c": [[1.7339, 0.93202, -0.12745, -0.010368], [2.1945, 0.64695, -0.29198, -0.042377],
          [2.5893, 0.45168, -0.36529, -0.050074], [3.0387, 0.45452, -0.33666, -0.041921],
          [3.5049, 0.52098, -0.29158, -0.033468], [3.9489, 0.58933, -0.25359, -0.02721]],
    "ct": [[2.5261, 0.61654, -0.37956, -0.060285], [2.85, 0.5272, -0.36622, -0.051695],
           [3.221, 0.5255, -0.32685, -0.041501], [3.652, 0.59758, -0.27483, -0.032081],
           [4.0712, 0.66428, -0.23464, -0.02546], [4.4735, 0.71757, -0.20681, -0.021196]],
}
# ---- MacKinnon (2010) critical values: tau(T) = b0 + b1/T + b2/T^2 + b3/T^3, rows 1%, 5%, 10% ---------------
TAU_2010 = {
    "n": [[[-2.56574, -2.2358, -3.627, 0.0], [-1.941, -0.2686, -3.365, 31.223], [-1.61682, 0.2656, -2.714, 25.364]]],
    "c": [[[-3.43035, -6.5393, -16.786, -79.433], [-2.86154, -2.8903, -4.234, -40.04], [-2.56677, -1.5384, -2.809, 0.0]],
          [[-3.89644, -10.9519, -33.527, 0.0], [-3.33613, -6.1101, -6.823, 0.0], [-3.04445, -4.2412, -2.72, 0.0]],
          [[-4.29374, -14.4354, -33.195, 47.433], [-3.74066, -8.5632, -10.852, 27.982], [-3.45218, -6.2143, -3.718, 0.0]],
          [[-4.64332, -18.1031, -37.972, 0.0], [-4.096, -11.2349, -11.175, 0.0], [-3.8102, -8.3931, -4.137, 0.0]],
          [[-4.95756, -21.8883, -45.142, 0.0], [-4.41519, -14.0405, -12.575, 0.0], [-4.13157, -10.7417, -3.784, 0.0]],
          [[-5.24568, -25.6688, -57.737, 88.639], [-4.70693, -16.9178, -17.492, 60.007], [-4.42501, -13.1875, -5.104, 27.877]]],
    "ct": [[[-3.95877, -9.0531, -28.428, -134.155], [-3.41049, -4.3904, -9.036, -45.374], [-3.12705, -2.5856, -3.925, -22.38]],
           [[-4.32762, -15.4387, -35.679, 0.0], [-3.78057, -9.5106, -12.074, 0.0], [-3.49631, -7.0815, -7.538, 21.892]],
           [[-4.66305, -18.7688, -49.793, 104.244], [-4.1189, -11.8922, -19.031, 77.332], [-3.83511, -9.0723, -8.504, 35.403]],
           [[-4.9694, -22.4694, -52.599, 51.314], [-4.42871, -14.5876, -18.228, 39.647], [-4.14633, -11.25, -9.873, 54.109]],
           [[-5.25276, -26.2183, -59.631, 50.646], [-4.71537, -17.3569, -22.66, 91.359], [-4.43422, -13.6078, -10.238, 76.781]],
           [[-5.51727, -29.976, -75.222, 202.253], [-4.98228, -20.305, -25.224, 132.03], [-4.70233, -16.1253, -9.836, 94.272]]],
}


def mackinnon_p(stat: float, regression: str = "c", N: int = 1) -> float:
    """Approximate asymptotic p-value: Phi(polynomial in tau), small-p and large-p branches (MacKinnon 1994)."""
    if stat > TAU_MAX[regression][N - 1]:
        return 1.0
    if stat < TAU_MIN[regression][N - 1]:
        return 0.0
    coef = TAU_SMALLP[regression][N - 1] if stat <= TAU_STAR[regression][N - 1] else TAU_LARGEP[regression][N - 1]
    z = sum(c * stat ** i for i, c in enumerate(coef))
    return float(norm.cdf(z))


def mackinnon_crit(N: int = 1, regression: str = "c", nobs: float = np.inf) -> dict:
    tab = np.asarray(TAU_2010[regression][N - 1])
    if not np.isfinite(nobs):
        vals = tab[:, 0]
    else:
        vals = tab[:, 0] + tab[:, 1] / nobs + tab[:, 2] / nobs ** 2 + tab[:, 3] / nobs ** 3
    return {"1%": float(vals[0]), "5%": float(vals[1]), "10%": float(vals[2])}


@dataclass
class ADFResult:
    stat: float
    pvalue: float
    usedlag: int
    nobs: int
    crit: dict
    icbest: float | None
    rho: float               # coefficient on y_{t-1} (= phi - 1)


def _design(x: np.ndarray, lags: int, regression: str):
    dx = np.diff(x)
    n = len(dx) - lags
    cols = [x[lags:len(x) - 1]]                                  # y_{t-1}
    for i in range(1, lags + 1):
        cols.append(dx[lags - i:len(dx) - i])                    # dy_{t-i}
    Xd = np.column_stack(cols) if cols else np.empty((n, 0))
    if regression == "c":
        Xd = np.column_stack([Xd, np.ones(n)])
    elif regression == "ct":
        Xd = np.column_stack([Xd, np.ones(n), np.arange(1, n + 1, dtype=float)])
    return dx[lags:], Xd


def adf(x, maxlag: int | None = None, regression: str = "c", autolag: str | None = "AIC") -> ADFResult:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    ntrend = {"n": 0, "c": 1, "ct": 2}[regression]
    if maxlag is None:
        maxlag = int(np.ceil(12.0 * (n / 100.0) ** 0.25))
        maxlag = min(n // 2 - ntrend - 1, maxlag)
        if maxlag < 0:
            raise ValueError("sample too short for ADF")
    icbest = None
    if autolag:
        # common sample: the last n - 1 - maxlag differences
        dy_full, X_full = _design(x, maxlag, regression)
        best = None
        for p in range(0, maxlag + 1):
            cols = [0] + list(range(1, p + 1)) + list(range(maxlag + 1, X_full.shape[1]))
            r = ols(dy_full, X_full[:, cols])
            ic = r.aic if autolag.upper() == "AIC" else r.bic
            if best is None or ic < best[0] - 1e-12:
                best = (ic, p)
        icbest, usedlag = best
    else:
        usedlag = maxlag
    dy, X = _design(x, usedlag, regression)
    r = ols(dy, X)
    stat = float(r.tvalues[0])
    return ADFResult(stat, mackinnon_p(stat, regression, 1), usedlag, len(dy),
                     mackinnon_crit(1, regression, len(dy)), icbest, float(r.params[0]))


@dataclass
class EGResult:
    stat: float
    pvalue: float
    crit: dict
    alpha: float
    beta: np.ndarray
    resid: np.ndarray
    usedlag: int
    nobs: int


def engle_granger(y, x, *, maxlag: int | None = None, autolag: str | None = "AIC") -> EGResult:
    """Two-step Engle-Granger test of y on x (x may have several columns). H0: no cointegration."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    X = x[:, None] if x.ndim == 1 else x
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[ok], X[ok]
    r = ols(y, X, add_const=True)
    res = adf(r.resid, maxlag=maxlag, regression="n", autolag=autolag)
    N = X.shape[1] + 1
    pv = mackinnon_p(res.stat, "c", N)
    crit = mackinnon_crit(N, "c", len(y) - 1)
    return EGResult(res.stat, pv, crit, float(r.params[0]), r.params[1:], r.resid, res.usedlag, len(y))
