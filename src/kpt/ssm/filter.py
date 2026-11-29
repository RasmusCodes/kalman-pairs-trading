"""The Kalman filter, written out step by step.

For each period t = 1..n (0-based in code) the filter carries the *predicted* state a_{t|t-1} and its covariance
P_{t|t-1} (what we believe about the hidden state before seeing y_t) and turns them into the *filtered* state
a_{t|t}, P_{t|t} (after seeing y_t), then pushes them through the transition equation to get the next prediction.

    innovation            v_t = y_t - d_t - Z_t a_{t|t-1}                 the forecast error of the observation
    innovation variance   F_t = Z_t P_{t|t-1} Z_t' + H_t                  state uncertainty + measurement noise
    Kalman gain           K_t = P_{t|t-1} Z_t' F_t^{-1}                    regression coefficient of a_t on v_t
    update (mean)         a_{t|t} = a_{t|t-1} + K_t v_t
    update (covariance)   P_{t|t} = (I - K_t Z_t) P_{t|t-1} (I - K_t Z_t)' + K_t H_t K_t'      (Joseph form)
    prediction (mean)     a_{t+1|t} = c_t + T_t a_{t|t}
    prediction (cov)      P_{t+1|t} = T_t P_{t|t} T_t' + R_t Q_t R_t'

The Gaussian log-likelihood follows from the prediction-error decomposition: the innovations are independent
N(0, F_t) given the past, so

    log L = -1/2 sum_t [ p log(2 pi) + log|F_t| + v_t' F_t^{-1} v_t ].

Numerical choices (see docs/math/02_kalman_filter.md):
* F_t is inverted through its Cholesky factor, never with np.linalg.inv.
* P_{t|t} uses the Joseph form, which stays symmetric positive semi-definite under rounding error; the textbook
  form (I - K Z) P loses symmetry and can turn indefinite when K is large (very diffuse priors).
* Missing observations (NaN) skip the update; a partially observed vector updates with the observed rows only.
* ``burn`` drops the first log-likelihood terms. With a large-variance ("approximately diffuse") prior the first
  m innovations carry the arbitrary prior variance in F_t, so they are usually excluded from the likelihood.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .model import StateSpaceModel

LOG2PI = float(np.log(2.0 * np.pi))


@dataclass
class FilterResult:
    """Everything the filter computes, kept so that intermediate quantities can be inspected and plotted."""

    a_pred: np.ndarray        # (n, m)    a_{t|t-1}
    P_pred: np.ndarray        # (n, m, m) P_{t|t-1}
    a_filt: np.ndarray        # (n, m)    a_{t|t}
    P_filt: np.ndarray        # (n, m, m) P_{t|t}
    v: np.ndarray             # (n, p)    innovations (NaN where unobserved)
    F: np.ndarray             # (n, p, p) innovation covariances
    K: np.ndarray             # (n, m, p) Kalman gains (zeros where unobserved)
    loglik_t: np.ndarray      # (n,)      per-period log-likelihood contributions (0 where unobserved or burned)
    a_next: np.ndarray        # (m,)      a_{n+1|n}
    P_next: np.ndarray        # (m, m)    P_{n+1|n}
    nobs_used: int            # observations that entered the likelihood
    burn: int

    @property
    def loglik(self) -> float:
        return float(np.sum(self.loglik_t))

    @property
    def std_innovations(self) -> np.ndarray:
        """v_t / sqrt(F_t) for univariate models; Cholesky-whitened innovations otherwise."""
        n, p = self.v.shape
        out = np.full((n, p), np.nan)
        for t in range(n):
            if np.all(np.isfinite(self.v[t])):
                if p == 1:
                    out[t, 0] = self.v[t, 0] / np.sqrt(self.F[t, 0, 0])
                else:
                    L = np.linalg.cholesky(self.F[t])
                    out[t] = np.linalg.solve(L, self.v[t])
        return out


def _chol_inv_quad(F: np.ndarray, v: np.ndarray):
    """Return (F^{-1} v, log|F|, F^{-1}) using a Cholesky factorisation (with a tiny jitter fallback)."""
    try:
        c = cho_factor(F, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        jitter = 1e-12 * max(1.0, float(np.trace(F)) / F.shape[0])
        c = cho_factor(F + jitter * np.eye(F.shape[0]), lower=True, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.diag(c[0]))))
    Finv_v = cho_solve(c, v, check_finite=False)
    Finv = cho_solve(c, np.eye(F.shape[0]), check_finite=False)
    return Finv_v, logdet, Finv


def kalman_filter(model: StateSpaceModel, y, *, burn: int = 0, joseph: bool = True) -> FilterResult:
    """Run the Kalman filter over observations ``y`` (shape (n,) or (n, p); NaN = missing).

    ``burn``: number of leading periods whose log-likelihood terms are dropped (approximate diffuse start).
    ``joseph``: use the Joseph-form covariance update (recommended); False uses P - K Z P (for comparison only).
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    n, p = y.shape
    if p != model.p:
        raise ValueError(f"y has {p} columns but the model has p={model.p}")
    need = model.nobs_required
    if need is not None and need < n:
        raise ValueError(f"time-varying matrices cover {need} periods but y has {n}")
    m = model.m
    I_m = np.eye(m)

    a_pred = np.empty((n, m))
    P_pred = np.empty((n, m, m))
    a_filt = np.empty((n, m))
    P_filt = np.empty((n, m, m))
    v_all = np.full((n, p), np.nan)
    F_all = np.full((n, p, p), np.nan)
    K_all = np.zeros((n, m, p))
    ll = np.zeros(n)

    a = model.a1.copy()
    P = model.P1.copy()
    used = 0
    for t in range(n):
        Z, H, T, RQR, d, c = model.at(t)
        a_pred[t] = a
        P_pred[t] = P
        obs = np.isfinite(y[t])
        if obs.all():
            Zt, Ht, yt, dt = Z, H, y[t], d
        elif obs.any():  # partially observed: keep the observed rows only (selection matrix W_t)
            Zt, Ht, yt, dt = Z[obs], H[np.ix_(obs, obs)], y[t, obs], d[obs]
        else:
            Zt = None
        if Zt is not None:
            v = yt - dt - Zt @ a
            F = Zt @ P @ Zt.T + Ht
            F = 0.5 * (F + F.T)
            Finv_v, logdet, Finv = _chol_inv_quad(F, v)
            PZt = P @ Zt.T
            K = PZt @ Finv                      # m x p_t
            a_f = a + K @ v
            if joseph:
                IKZ = I_m - K @ Zt
                P_f = IKZ @ P @ IKZ.T + K @ Ht @ K.T
            else:
                P_f = P - K @ Zt @ P
            P_f = 0.5 * (P_f + P_f.T)
            if t >= burn:
                ll[t] = -0.5 * (len(v) * LOG2PI + logdet + float(v @ Finv_v))
                used += 1
            if obs.all():
                v_all[t] = v
                F_all[t] = F
                K_all[t] = K
            else:
                v_all[t, obs] = v
                F_all[t][np.ix_(obs, obs)] = F
                K_all[t][:, obs] = K
        else:
            a_f, P_f = a, P
        a_filt[t] = a_f
        P_filt[t] = P_f
        a = c + T @ a_f
        P = T @ P_f @ T.T + RQR
        P = 0.5 * (P + P.T)

    return FilterResult(a_pred, P_pred, a_filt, P_filt, v_all, F_all, K_all, ll, a, P, used, burn)


def forecast_observations(model: StateSpaceModel, res: FilterResult, t: int):
    """One-step-ahead forecast of y_t from information up to t-1: mean d_t + Z_t a_{t|t-1}, covariance F_t."""
    Z, H, _, _, d, _ = model.at(t)
    mean = d + Z @ res.a_pred[t]
    cov = Z @ res.P_pred[t] @ Z.T + H
    return mean, cov
