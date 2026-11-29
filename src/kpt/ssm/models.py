"""Builders for the state-space models used in the lab.

1. local level                    y_t = mu_t + eps_t,                mu_{t+1} = mu_t + eta_t
2. dynamic (time-varying) regression
                                  y_t = x_t' beta_t + eps_t,         beta_{t+1} = beta_t + eta_t
   For a pair, x_t = [1, log P^B_t] and beta_t = [alpha_t, hedge ratio_t]: the "Kalman hedge ratio".
3. partial-cointegration spread model (after Clegg & Krauss 2018, with a time-varying hedge ratio)
                                  y_t = beta_t x_t + l_t + m_t + eps_t
                                  beta_{t+1} = beta_t + eta^b_t        slow random-walk hedge ratio
                                  l_{t+1}    = l_t + eta^l_t           permanent (random-walk) part of the spread
                                  m_{t+1}    = phi m_t + eta^m_t       mean-reverting (AR(1)) part of the spread
   Only m_t is a tradable deviation; l_t is drift a trader cannot expect back.
4. common-trend model for a basket (Stock-Watson common trends):
                                  y_{i,t} = mu_i + lambda_i tau_t + m_{i,t} + eps_{i,t}
                                  tau_{t+1} = tau_t + eta_t,   m_{i,t+1} = phi_i m_{i,t} + u_{i,t}
   A multivariate observation vector sharing one stochastic trend; each m_{i,t} is that name's deviation.
"""
from __future__ import annotations

import numpy as np

from .model import StateSpaceModel

DIFFUSE = 1e6


def chan_delta_to_q(delta: float) -> float:
    """Chan (2013) writes the process noise as Vw = delta / (1 - delta) * I; return that variance."""
    if not 0.0 <= delta < 1.0:
        raise ValueError("delta must be in [0, 1)")
    return delta / (1.0 - delta)


def local_level(q: float, h: float, a1: float = 0.0, P1: float = DIFFUSE) -> StateSpaceModel:
    return StateSpaceModel(Z=[[1.0]], H=[[h]], T=[[1.0]], Q=[[q]], a1=[a1], P1=[[P1]],
                           state_names=["level"], obs_names=["y"])


def regression_design(x, intercept: bool = True) -> np.ndarray:
    """Time-varying design Z_t (n, 1, k) from regressors x (n,) or (n, k)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if intercept:
        x = np.column_stack([np.ones(len(x)), x])
    return x[:, None, :]


def dynamic_regression(x, q, h: float, *, intercept: bool = True, a1=None, P1=None,
                       names=None) -> StateSpaceModel:
    """Random-walk-coefficient regression. ``q`` = scalar, vector (diagonal) or full k x k process covariance."""
    Z = regression_design(x, intercept)
    k = Z.shape[-1]
    q = np.asarray(q, dtype=float)
    Q = np.eye(k) * q if q.ndim == 0 else (np.diag(q) if q.ndim == 1 else q)
    a1 = np.zeros(k) if a1 is None else np.asarray(a1, dtype=float)
    P1 = np.eye(k) * DIFFUSE if P1 is None else np.asarray(P1, dtype=float)
    if P1.ndim == 0:
        P1 = np.eye(k) * float(P1)
    if names is None:
        names = (["alpha"] if intercept else []) + [f"beta{i}" if k - intercept > 1 else "beta"
                                                    for i in range(k - intercept)]
    return StateSpaceModel(Z=Z, H=[[h]], T=np.eye(k), Q=Q, a1=a1, P1=P1, state_names=names, obs_names=["y"])


def pairs_regression(x, q_alpha: float, q_beta: float, h: float, *, a1=(0.0, 1.0), P1=DIFFUSE,
                     center: float = 0.0) -> StateSpaceModel:
    """y_t = alpha_t + beta_t (x_t - c) + eps_t with independent random walks for alpha and beta.

    With c = 0 this is the textbook (Chan 2013) form. Centring (c = first observation of x) makes alpha the level of
    the fit at the data instead of at log-price zero; the hedge ratio and every fitted value are unchanged, but the
    design is well conditioned and a random-walk step in beta pivots the line around the data.
    """
    x = np.asarray(x, float) - float(center)
    mod = dynamic_regression(x, [q_alpha, q_beta], h, intercept=True, a1=np.asarray(a1, float),
                             P1=np.eye(2) * P1 if np.ndim(P1) == 0 else P1, names=["alpha", "beta"])
    mod.meta["center"] = float(center)
    return mod


def partial_cointegration(x, *, phi: float, q_beta: float, q_level: float, q_m: float, h: float,
                          beta0: float = 1.0, level0: float = 0.0, P_beta0: float = 1.0,
                          P_level0: float = DIFFUSE) -> StateSpaceModel:
    """Spread model with a slow random-walk hedge ratio, a random-walk spread level and an AR(1) spread.

    The AR(1) state starts from its stationary distribution N(0, q_m / (1 - phi^2)).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    Z = np.empty((n, 1, 3))
    Z[:, 0, 0] = x
    Z[:, 0, 1] = 1.0
    Z[:, 0, 2] = 1.0
    T = np.diag([1.0, 1.0, phi])
    Q = np.diag([q_beta, q_level, q_m])
    var_m = q_m / max(1e-12, 1.0 - phi * phi)
    return StateSpaceModel(Z=Z, H=[[h]], T=T, Q=Q, a1=[beta0, level0, 0.0],
                           P1=np.diag([P_beta0, P_level0, var_m]),
                           state_names=["beta", "level", "m"], obs_names=["y"])


def common_trend(p: int, *, loadings, mu, phi, q_trend: float, q_idio, h, trend0: float = 0.0,
                 P_trend0: float = DIFFUSE) -> StateSpaceModel:
    """p assets loading on one random-walk trend plus independent AR(1) deviations (multivariate observations)."""
    lam = np.asarray(loadings, dtype=float).reshape(p)
    phi = np.asarray(phi, dtype=float).reshape(p)
    q_idio = np.asarray(q_idio, dtype=float).reshape(p)
    h = np.asarray(h, dtype=float).reshape(p) if np.ndim(h) else np.full(p, float(h))
    m = 1 + p
    Z = np.zeros((p, m))
    Z[:, 0] = lam
    Z[:, 1:] = np.eye(p)
    T = np.diag(np.concatenate([[1.0], phi]))
    Q = np.diag(np.concatenate([[q_trend], q_idio]))
    var_m = q_idio / np.maximum(1e-12, 1.0 - phi ** 2)
    P1 = np.diag(np.concatenate([[P_trend0], var_m]))
    a1 = np.concatenate([[trend0], np.zeros(p)])
    return StateSpaceModel(Z=Z, H=np.diag(h), T=T, Q=Q, d=np.asarray(mu, float).reshape(p), a1=a1, P1=P1,
                           state_names=["trend"] + [f"m{i}" for i in range(p)],
                           obs_names=[f"y{i}" for i in range(p)])
