"""Rauch-Tung-Striebel (fixed-interval) smoother.

The filter answers "what is the state at t given data up to t"; the smoother answers "given ALL data 1..n".
Running backwards from the last filtered state (where smoothed = filtered):

    smoother gain   J_t     = P_{t|t} T_t' P_{t+1|t}^{-1}
    mean            a_{t|n} = a_{t|t} + J_t (a_{t+1|n} - a_{t+1|t})
    covariance      P_{t|n} = P_{t|t} + J_t (P_{t+1|n} - P_{t+1|t}) J_t'
    lag-one cov     P_{t+1,t|n} = Cov(a_{t+1}, a_t | y_1..y_n) = P_{t+1|n} J_t'

J_t is the regression coefficient of a_t on a_{t+1} given data to t, so the correction says: "the future told us
a_{t+1} differs from what we predicted; move a_t by the part of that surprise it explains".

The smoothed path uses future data, so it is NEVER a trading signal. It is used for estimation (EM), for
diagnosing where a relationship changed, and for comparing a filter's real-time estimate with hindsight.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, solve

from .filter import FilterResult
from .model import StateSpaceModel


@dataclass
class SmootherResult:
    a_smooth: np.ndarray      # (n, m)    a_{t|n}
    P_smooth: np.ndarray      # (n, m, m) P_{t|n}
    P_lag1: np.ndarray        # (n, m, m) P_lag1[t] = Cov(a_t, a_{t-1} | Y_n) for t >= 1 (P_lag1[0] = NaN)
    J: np.ndarray             # (n, m, m) smoother gains (J[n-1] = 0)


def _right_solve(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return A B^{-1} for symmetric positive (semi-)definite B, falling back to the pseudo-inverse."""
    try:
        return solve(B, A.T, assume_a="pos", check_finite=False).T
    except (LinAlgError, ValueError):
        return A @ np.linalg.pinv(B)


def rts_smoother(model: StateSpaceModel, res: FilterResult) -> SmootherResult:
    n, m = res.a_filt.shape
    a_s = np.empty((n, m))
    P_s = np.empty((n, m, m))
    P_l = np.full((n, m, m), np.nan)
    J_all = np.zeros((n, m, m))
    a_s[-1] = res.a_filt[-1]
    P_s[-1] = res.P_filt[-1]
    for t in range(n - 2, -1, -1):
        _, _, T, _, _, _ = model.at(t)
        Pf = res.P_filt[t]
        Pp_next = res.P_pred[t + 1]
        J = _right_solve(Pf @ T.T, Pp_next)
        a_s[t] = res.a_filt[t] + J @ (a_s[t + 1] - res.a_pred[t + 1])
        Ps = Pf + J @ (P_s[t + 1] - Pp_next) @ J.T
        P_s[t] = 0.5 * (Ps + Ps.T)
        P_l[t + 1] = P_s[t + 1] @ J.T
        J_all[t] = J
    return SmootherResult(a_s, P_s, P_l, J_all)
