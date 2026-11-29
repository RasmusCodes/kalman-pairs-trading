"""EM algorithm for the noise covariances (Shumway & Stoffer 1982).

If the states were observed, Q and H would be simple sample covariances of the state and measurement errors. They
are not, so EM alternates:

E-step  run filter + RTS smoother and form the expected sufficient statistics
            E[a_t a_t']      = P_{t|n} + a_{t|n} a_{t|n}'
            E[a_t a_{t-1}']  = P_{t,t-1|n} + a_{t|n} a_{t-1|n}'
M-step  maximise the expected complete-data log-likelihood:
            Q_new = 1/(n-1) sum_{t>=2} E[(a_t - T a_{t-1})(a_t - T a_{t-1})']
                  = 1/(n-1) sum [ S_tt - S_t,t-1 T' - T S_t,t-1' + T S_t-1,t-1 T' ]
            H_new = 1/n sum_t [ (y_t - d - Z_t a_{t|n})(y_t - d - Z_t a_{t|n})' + Z_t P_{t|n} Z_t' ]

Each iteration cannot decrease the likelihood (a property the tests check). EM is robust far from the optimum but
converges slowly near it; the lab uses it as a cross-check of direct MLE and to compare with ``pykalman``.
Assumptions here: T, Z, R = I, c = 0 are known; only Q, H (full or diagonal) and optionally a1 are estimated;
fully missing periods are allowed (partially missing vectors are not).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filter import kalman_filter
from .model import StateSpaceModel
from .smoother import rts_smoother


@dataclass
class EMResult:
    model: StateSpaceModel
    loglik_path: list[float]
    n_iter: int


def em_step(model: StateSpaceModel, y: np.ndarray, *, diag_Q: bool = True, diag_H: bool = True,
            estimate_a1: bool = False, update_Q: bool = True, update_H: bool = True):
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    n, p = y.shape
    res = kalman_filter(model, y)
    sm = rts_smoother(model, res)
    a, P, PL = sm.a_smooth, sm.P_smooth, sm.P_lag1
    m = model.m
    new = {}
    if update_Q:
        acc = np.zeros((m, m))
        for t in range(1, n):
            _, _, T, _, _, c = model.at(t - 1)
            S11 = P[t] + np.outer(a[t], a[t])
            S10 = PL[t] + np.outer(a[t], a[t - 1])
            S00 = P[t - 1] + np.outer(a[t - 1], a[t - 1])
            # with drift c: E[(a_t - c - T a_{t-1})(...)'] expands with c terms
            e = S11 - S10 @ T.T - T @ S10.T + T @ S00 @ T.T
            if np.any(c):
                mt = a[t] - T @ a[t - 1]
                e = e - np.outer(c, mt) - np.outer(mt, c) + np.outer(c, c)
            acc += e
        Qn = acc / (n - 1)
        Qn = 0.5 * (Qn + Qn.T)
        new["Q"] = np.diag(np.diag(Qn)) if diag_Q else Qn
    if update_H:
        acc = np.zeros((p, p))
        cnt = 0
        for t in range(n):
            if not np.all(np.isfinite(y[t])):
                continue
            Z, _, _, _, d, _ = model.at(t)
            r = y[t] - d - Z @ a[t]
            acc += np.outer(r, r) + Z @ P[t] @ Z.T
            cnt += 1
        Hn = acc / cnt
        Hn = 0.5 * (Hn + Hn.T)
        new["H"] = np.diag(np.diag(Hn)) if diag_H else Hn
    if estimate_a1:
        new["a1"] = a[0].copy()
    return model.with_(**new), res.loglik


def em(model: StateSpaceModel, y, *, n_iter: int = 50, tol: float = 1e-8, **kw) -> EMResult:
    path = []
    cur = model
    for _ in range(n_iter):
        nxt, ll = em_step(cur, y, **kw)
        path.append(ll)
        cur = nxt
        if len(path) > 1 and abs(path[-1] - path[-2]) < tol * (1.0 + abs(path[-2])):
            break
    path.append(kalman_filter(cur, y).loglik)
    return EMResult(cur, path, len(path) - 1)
