"""Steady state of the Kalman filter and its link to exponential smoothing and rolling windows.

For a time-invariant model the prediction covariance obeys the Riccati recursion

    P_{t+1} = T P_t T' - T P_t Z' (Z P_t Z' + H)^{-1} Z P_t T' + R Q R'

which (for a detectable, stabilisable system) converges to a fixed point P_bar: the filter "forgets" its prior and
the gain settles at K_bar = P_bar Z' (Z P_bar Z' + H)^{-1}.

Local level model (y_t = mu_t + eps, mu_{t+1} = mu_t + eta, Var eta / Var eps = q): the fixed point solves
P^2 - q h P - q h^2 = 0, so

    P_bar = h (q + sqrt(q^2 + 4q)) / 2,     K_bar = P_bar / (P_bar + h)

and the steady-state filter is a_{t|t} = a_{t-1|t-1} + K_bar (y_t - a_{t-1|t-1}): exponential smoothing with weight
K_bar (Muth 1960). The signal-to-noise ratio q therefore fixes how fast the estimate forgets, exactly like the
window length of a rolling regression. An EWMA with weight K has the same mean lag as a rolling window of about
(2 - K) / K observations (centre of mass (1 - K)/K versus (L - 1)/2).
"""
from __future__ import annotations

import numpy as np


def riccati_fixed_point(T, Z, H, RQR, P0=None, tol: float = 1e-12, max_iter: int = 100000):
    T, Z, H, RQR = (np.atleast_2d(np.asarray(a, float)) for a in (T, Z, H, RQR))
    m = T.shape[0]
    P = np.eye(m) if P0 is None else np.asarray(P0, float)
    path = []
    for i in range(max_iter):
        F = Z @ P @ Z.T + H
        K = P @ Z.T @ np.linalg.inv(F)
        Pf = P - K @ Z @ P
        Pn = T @ Pf @ T.T + RQR
        Pn = 0.5 * (Pn + Pn.T)
        path.append(float(np.trace(Pn)))
        if np.max(np.abs(Pn - P)) < tol * max(1.0, np.max(np.abs(P))):
            P = Pn
            break
        P = Pn
    F = Z @ P @ Z.T + H
    K = P @ Z.T @ np.linalg.inv(F)
    return {"P_pred": P, "F": F, "K": K, "iterations": i + 1, "trace_path": np.array(path)}


def local_level_steady_state(q: float, h: float = 1.0) -> dict:
    P = h * (q + np.sqrt(q * q + 4.0 * q)) / 2.0
    K = P / (P + h)
    return {"P_pred": P, "K": K, "ewma_weight": K, "equiv_window": (2.0 - K) / K}


def ewma_weight_to_window(K: float) -> float:
    return (2.0 - K) / K


def window_to_ewma_weight(L: float) -> float:
    return 2.0 / (L + 1.0)
