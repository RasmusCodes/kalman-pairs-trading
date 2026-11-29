"""Specialised filters for the two trading models, written with scalar arithmetic.

They compute exactly what ``kalman_filter`` computes for the same model (the tests check agreement to ~1e-10), but
avoid small-matrix overhead so that maximum likelihood over thousands of pair-periods stays fast:

* ``dynreg_filter``      2-state regression  y_t = alpha_t + beta_t x_t + eps_t,  T = I, Q = diag(qa, qb)
* ``dynreg_filter_batch``the same, vectorised over B parameter sets / series (used for process-noise grids)
* ``pci_filter``         3-state partial-cointegration model  y_t = beta_t x_t + l_t + m_t + eps_t

Unrolled 2-state algebra (P_{t|t-1} = [[p11, p12], [p12, p22]], Z_t = [1, x_t]):
    g   = P Z' = [p11 + p12 x, p12 + p22 x]
    F   = Z P Z' + h = g1 + g2 x + h
    K   = g / F
    a_f = a + K1 v,  b_f = b + K2 v          with v = y - a - b x
    P_f = (I - K Z) P (I - K Z)' + h K K'    (Joseph form, multiplied out below)
    P_{t+1|t} = P_f + diag(qa, qb)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize

from .mle import MLEResult, Param, fit, to_natural

LOG2PI = math.log(2.0 * math.pi)


# ----------------------------------------------------------------------------------------------------------------
# 2-state dynamic regression
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class DynRegPaths:
    alpha_pred: np.ndarray
    beta_pred: np.ndarray
    alpha_filt: np.ndarray
    beta_filt: np.ndarray
    P_pred: np.ndarray      # (n, 3): p11, p12, p22 of P_{t|t-1}
    P_filt: np.ndarray      # (n, 3)
    v: np.ndarray
    F: np.ndarray
    K: np.ndarray           # (n, 2)
    loglik_t: np.ndarray
    state_next: tuple       # (a, b, p11, p12, p22) = prediction for the period after the sample

    @property
    def loglik(self) -> float:
        return float(np.nansum(self.loglik_t))

    @property
    def z(self) -> np.ndarray:
        return self.v / np.sqrt(self.F)


def dynreg_filter(y, x, q_alpha: float, q_beta: float, h: float, *, a0: float = 0.0, b0: float = 1.0,
                  P0=(1e6, 0.0, 1e6), burn: int = 2, q_ab: float = 0.0, init_state=None) -> DynRegPaths:
    """Scalar 2-state filter. ``q_ab`` = process covariance of (alpha, beta) shocks (non-zero for the
    uncentred Chan model expressed in centred coordinates, see ``chan_q``). ``init_state`` = (a, b, p11, p12, p22)
    continues an earlier run (e.g. formation -> trading window) instead of starting from the prior."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(y)
    out = np.full((n, 16), np.nan)
    if init_state is None:
        a, b = float(a0), float(b0)
        p11, p12, p22 = (float(v) for v in P0)
    else:
        a, b, p11, p12, p22 = (float(v) for v in init_state)
    qa, qb, hh, qab = float(q_alpha), float(q_beta), float(h), float(q_ab)
    yl, xl = y.tolist(), x.tolist()
    for t in range(n):
        row = out[t]
        yt, xt = yl[t], xl[t]
        row[0], row[1], row[4], row[5], row[6] = a, b, p11, p12, p22
        if yt == yt and xt == xt:  # both finite (NaN != NaN)
            g1 = p11 + p12 * xt
            g2 = p12 + p22 * xt
            F = g1 + g2 * xt + hh
            if not F > 0.0:  # numerical breakdown (should not happen with a centred regressor)
                out[t:, 14] = -np.inf
                return DynRegPaths(out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4:7], out[:, 7:10],
                                   out[:, 10], out[:, 11], out[:, 12:14], out[:, 14], (a, b, p11, p12, p22))
            K1 = g1 / F
            K2 = g2 / F
            v = yt - a - b * xt
            a = a + K1 * v
            b = b + K2 * v
            # Joseph form: (I - K Z) P (I - K Z)' + h K K'
            A11, A12, A21, A22 = 1.0 - K1, -K1 * xt, -K2, 1.0 - K2 * xt
            M11 = A11 * p11 + A12 * p12
            M12 = A11 * p12 + A12 * p22
            M21 = A21 * p11 + A22 * p12
            M22 = A21 * p12 + A22 * p22
            f11 = M11 * A11 + M12 * A12 + hh * K1 * K1
            f12 = M11 * A21 + M12 * A22 + hh * K1 * K2
            f22 = M21 * A21 + M22 * A22 + hh * K2 * K2
            row[10], row[11], row[12], row[13] = v, F, K1, K2
            if t >= burn:
                row[14] = -0.5 * (LOG2PI + math.log(F) + v * v / F)
            else:
                row[14] = 0.0
        else:
            f11, f12, f22 = p11, p12, p22
            row[14] = 0.0
        row[2], row[3], row[7], row[8], row[9] = a, b, f11, f12, f22
        p11, p12, p22 = f11 + qa, f12 + qab, f22 + qb
    return DynRegPaths(out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4:7], out[:, 7:10], out[:, 10],
                       out[:, 11], out[:, 12:14], out[:, 14], (a, b, p11, p12, p22))


def dynreg_loglik(y, x, q_alpha: float, q_beta: float, h: float, *, a0: float = 0.0, b0: float = 1.0,
                  P0=(1e6, 0.0, 1e6), burn: int = 2, q_ab: float = 0.0) -> float:
    """Log-likelihood only (no paths stored): the inner loop of maximum likelihood. Same algebra as dynreg_filter."""
    a, b = float(a0), float(b0)
    p11, p12, p22 = (float(v) for v in P0)
    qa, qb, hh, qab = float(q_alpha), float(q_beta), float(h), float(q_ab)
    ll = 0.0
    log = math.log
    for t, (yt, xt) in enumerate(zip(y.tolist() if hasattr(y, "tolist") else y, x.tolist() if hasattr(x, "tolist") else x)):
        if yt == yt and xt == xt:
            g1 = p11 + p12 * xt
            g2 = p12 + p22 * xt
            F = g1 + g2 * xt + hh
            if not F > 0.0:
                return -math.inf
            K1 = g1 / F
            K2 = g2 / F
            v = yt - a - b * xt
            a += K1 * v
            b += K2 * v
            A11, A12, A21, A22 = 1.0 - K1, -K1 * xt, -K2, 1.0 - K2 * xt
            M11 = A11 * p11 + A12 * p12
            M12 = A11 * p12 + A12 * p22
            M21 = A21 * p11 + A22 * p12
            M22 = A21 * p12 + A22 * p22
            p11 = M11 * A11 + M12 * A12 + hh * K1 * K1 + qa
            p12 = M11 * A21 + M12 * A22 + hh * K1 * K2 + qab
            p22 = M21 * A21 + M22 * A22 + hh * K2 * K2 + qb
            if t >= burn:
                ll -= 0.5 * (LOG2PI + log(F) + v * v / F)
        else:
            p11 += qa
            p12 += qab
            p22 += qb
    return ll


def dynreg_loglik_batch(y, x, q_alpha, q_beta, h, *, a0=0.0, b0=1.0, P0=(1e6, 0.0, 1e6), burn: int = 2,
                        return_paths: bool = False, q_ab=0.0):
    """Vectorised over B: y, x of shape (n,) or (n, B); q_alpha, q_beta, h scalars or (B,)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    qa, qb, hh = (np.atleast_1d(np.asarray(v, float)) for v in (q_alpha, q_beta, h))
    B = max(len(qa), len(qb), len(hh), y.shape[1] if y.ndim == 2 else 1, x.shape[1] if x.ndim == 2 else 1)
    Y = np.broadcast_to(y.reshape(len(y), -1), (len(y), B))
    X = np.broadcast_to(x.reshape(len(x), -1), (len(x), B))
    qa, qb, hh = (np.broadcast_to(v, (B,)).astype(float) for v in (qa, qb, hh))
    qab = np.broadcast_to(np.atleast_1d(np.asarray(q_ab, float)), (B,)).astype(float)
    n = len(Y)
    a = np.broadcast_to(np.asarray(a0, float), (B,)).copy()
    b = np.broadcast_to(np.asarray(b0, float), (B,)).copy()
    p11 = np.full(B, float(P0[0]))
    p12 = np.full(B, float(P0[1]))
    p22 = np.full(B, float(P0[2]))
    ll = np.zeros(B)
    if return_paths:
        paths = {k: np.full((n, B), np.nan) for k in ("alpha_pred", "beta_pred", "alpha_filt", "beta_filt", "v", "F",
                                                       "p22_filt", "p22_pred")}
    for t in range(n):
        yt, xt = Y[t], X[t]
        ok = np.isfinite(yt) & np.isfinite(xt)
        xs = np.where(ok, xt, 0.0)
        g1 = p11 + p12 * xs
        g2 = p12 + p22 * xs
        F = g1 + g2 * xs + hh
        bad = ok & ~(F > 0.0)
        F = np.where(F > 0.0, F, 1.0)
        K1 = np.where(ok, g1 / F, 0.0)
        K2 = np.where(ok, g2 / F, 0.0)
        v = np.where(ok, yt - a - b * xs, 0.0)
        if return_paths:
            paths["alpha_pred"][t], paths["beta_pred"][t], paths["p22_pred"][t] = a, b, p22
            paths["v"][t] = np.where(ok, v, np.nan)
            paths["F"][t] = np.where(ok, F, np.nan)
        a = a + K1 * v
        b = b + K2 * v
        A11, A12, A21, A22 = 1.0 - K1, -K1 * xs, -K2, 1.0 - K2 * xs
        M11 = A11 * p11 + A12 * p12
        M12 = A11 * p12 + A12 * p22
        M21 = A21 * p11 + A22 * p12
        M22 = A21 * p12 + A22 * p22
        f11 = M11 * A11 + M12 * A12 + hh * K1 * K1
        f12 = M11 * A21 + M12 * A22 + hh * K1 * K2
        f22 = M21 * A21 + M22 * A22 + hh * K2 * K2
        if t >= burn:
            ll += np.where(ok, -0.5 * (LOG2PI + np.log(F) + v * v / F), 0.0)
        ll = np.where(bad, -np.inf, ll)
        if return_paths:
            paths["alpha_filt"][t], paths["beta_filt"][t], paths["p22_filt"][t] = a, b, f22
        p11, p12, p22 = f11 + qa, f12 + qab, f22 + qb
    return (ll, paths) if return_paths else ll


def chan_q(q_alpha: float, q_beta: float, center: float):
    """Process covariance of the UNcentred model (alpha at x = 0) expressed for the centred state
    (alpha' = alpha + beta c, beta):  Q' = A Q A',  A = [[1, c], [0, 1]]  ->  (q_alpha', q_beta', q_ab')."""
    return q_alpha + center * center * q_beta, q_beta, center * q_beta


def first_finite(x) -> float:
    x = np.asarray(x, float)
    i = np.flatnonzero(np.isfinite(x))
    return float(x[i[0]]) if len(i) else 0.0


def fit_dynreg(y, x, *, burn: int = 2, P0=(1e6, 0.0, 1e6), a0: float = 0.0, b0: float = 1.0,
               mode: str = "free", center: float | str | None = "first") -> MLEResult:
    """MLE of the random-walk-coefficient regression.

    mode 'free': (q_alpha, q_beta, h) all estimated;  mode 'equal': q_alpha = q_beta = q (Chan's isotropic Vw).
    center: the regressor is replaced by x - c ('first' = first observation, a float, or None for no centring).
    Centring matters: with log prices near 4 the columns [1, x_t] are nearly collinear and a large diffuse prior
    destroys precision (docs/math/02_kalman_filter.md, "Conditioning").
    """
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    c = first_finite(x) if center == "first" else (0.0 if center is None else float(center))
    x = x - c
    resid_var = float(np.nanvar(np.diff(y))) if len(y) > 2 else 1e-4
    if mode == "free":
        specs = [Param("q_alpha", resid_var * 1e-2, "log"), Param("q_beta", 1e-6, "log"),
                 Param("h", resid_var * 0.5, "log")]

        def nll(u):
            qa, qb, h = to_natural(u, specs)
            return -dynreg_loglik(y, x, qa, qb, h, a0=a0, b0=b0, P0=P0, burn=burn)

        extra = [[resid_var * 1e-4, 1e-8, resid_var], [resid_var, 1e-4, resid_var * 0.1]]
    elif mode == "equal":
        specs = [Param("q", 1e-6, "log"), Param("h", resid_var * 0.5, "log")]

        def nll(u):
            q, h = to_natural(u, specs)
            return -dynreg_loglik(y, x, q, q, h, a0=a0, b0=b0, P0=P0, burn=burn)

        extra = [[1e-8, resid_var], [1e-3, resid_var * 0.1]]
    else:
        raise ValueError(mode)
    nobs = int(np.sum(np.isfinite(y) & np.isfinite(x))) - burn
    res = fit(nll, specs, nobs, extra_starts=extra)
    res.starts.append({"center": c})
    return res


# ----------------------------------------------------------------------------------------------------------------
# 3-state partial-cointegration spread model
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class PCIPaths:
    state_pred: np.ndarray    # (n, 3) beta, level, m  (a_{t|t-1})
    state_filt: np.ndarray    # (n, 3) a_{t|t}
    var_filt: np.ndarray      # (n, 3) diagonal of P_{t|t}
    var_pred: np.ndarray      # (n, 3) diagonal of P_{t|t-1}
    v: np.ndarray
    F: np.ndarray
    loglik_t: np.ndarray
    state_next: tuple

    @property
    def loglik(self) -> float:
        return float(np.nansum(self.loglik_t))


def pci_filter(y, x, *, phi: float, q_beta: float, q_level: float, q_m: float, h: float, beta0: float,
               level0: float, P_beta0: float = 1.0, P_level0: float = 1.0, m0: float = 0.0, burn: int = 0,
               init_state=None) -> PCIPaths:
    """``init_state`` = (b, l, m, p11, p12, p13, p22, p23, p33) continues a previous run (overrides the prior)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(y)
    sp = np.full((n, 3), np.nan)
    sf = np.full((n, 3), np.nan)
    vf = np.full((n, 3), np.nan)
    vp = np.full((n, 3), np.nan)
    vv = np.full(n, np.nan)
    FF = np.full(n, np.nan)
    ll = np.zeros(n)
    ph, qb, ql, qm, hh = float(phi), float(q_beta), float(q_level), float(q_m), float(h)
    if init_state is None:
        b, l, m = float(beta0), float(level0), float(m0)
        p11, p12, p13 = float(P_beta0), 0.0, 0.0
        p22, p23 = float(P_level0), 0.0
        p33 = qm / max(1e-12, 1.0 - ph * ph)
    else:
        b, l, m, p11, p12, p13, p22, p23, p33 = (float(v) for v in init_state)
    yl, xl = y.tolist(), x.tolist()
    for t in range(n):
        yt, xt = yl[t], xl[t]
        sp[t] = (b, l, m)
        vp[t] = (p11, p22, p33)
        if yt == yt and xt == xt:
            g1 = p11 * xt + p12 + p13
            g2 = p12 * xt + p22 + p23
            g3 = p13 * xt + p23 + p33
            F = g1 * xt + g2 + g3 + hh
            if not F > 0.0:
                ll[t:] = -np.inf
                return PCIPaths(sp, sf, vf, vp, vv, FF, ll, (b, l, m, p11, p12, p13, p22, p23, p33))
            v = yt - b * xt - l - m
            iF = 1.0 / F
            b += g1 * iF * v
            l += g2 * iF * v
            m += g3 * iF * v
            f11 = p11 - g1 * g1 * iF
            f12 = p12 - g1 * g2 * iF
            f13 = p13 - g1 * g3 * iF
            f22 = p22 - g2 * g2 * iF
            f23 = p23 - g2 * g3 * iF
            f33 = p33 - g3 * g3 * iF
            vv[t], FF[t] = v, F
            if t >= burn:
                ll[t] = -0.5 * (LOG2PI + math.log(F) + v * v * iF)
        else:
            f11, f12, f13, f22, f23, f33 = p11, p12, p13, p22, p23, p33
        sf[t] = (b, l, m)
        vf[t] = (f11, f22, f33)
        # predict: T = diag(1, 1, phi)
        m = ph * m
        p11, p12, p13 = f11 + qb, f12, ph * f13
        p22, p23 = f22 + ql, ph * f23
        p33 = ph * ph * f33 + qm
    return PCIPaths(sp, sf, vf, vp, vv, FF, ll, (b, l, m, p11, p12, p13, p22, p23, p33))


def pci_loglik(y, x, phi, q_beta, q_level, q_m, h, beta0, level0, P_beta0=1.0, P_level0=1.0, burn: int = 0) -> float:
    """Log-likelihood only for the partial-cointegration model (inner loop of fit_pci)."""
    ph, qb, ql, qm, hh = float(phi), float(q_beta), float(q_level), float(q_m), float(h)
    b, l, m = float(beta0), float(level0), 0.0
    p11, p12, p13, p22, p23 = float(P_beta0), 0.0, 0.0, float(P_level0), 0.0
    p33 = qm / max(1e-12, 1.0 - ph * ph)
    ll = 0.0
    log = math.log
    for t, (yt, xt) in enumerate(zip(y.tolist(), x.tolist())):
        if yt == yt and xt == xt:
            g1 = p11 * xt + p12 + p13
            g2 = p12 * xt + p22 + p23
            g3 = p13 * xt + p23 + p33
            F = g1 * xt + g2 + g3 + hh
            if not F > 0.0:
                return -math.inf
            iF = 1.0 / F
            v = yt - b * xt - l - m
            b += g1 * iF * v
            l += g2 * iF * v
            m += g3 * iF * v
            f11 = p11 - g1 * g1 * iF
            f12 = p12 - g1 * g2 * iF
            f13 = p13 - g1 * g3 * iF
            f22 = p22 - g2 * g2 * iF
            f23 = p23 - g2 * g3 * iF
            f33 = p33 - g3 * g3 * iF
            if t >= burn:
                ll -= 0.5 * (LOG2PI + log(F) + v * v * iF)
        else:
            f11, f12, f13, f22, f23, f33 = p11, p12, p13, p22, p23, p33
        m = ph * m
        p11, p12, p13 = f11 + qb, f12, ph * f13
        p22, p23 = f22 + ql, ph * f23
        p33 = ph * ph * f33 + qm
    return ll


PCI_NAMES = ("phi", "q_beta", "q_level", "q_m", "h")


def fit_pci(y, x, *, beta0: float, level0: float, P_beta0: float = 0.25, P_level0: float = 0.25,
            fix_q_beta: float | None = None, burn: int = 0, center: float | str | None = "first") -> MLEResult:
    """MLE of the partial-cointegration spread model. ``fix_q_beta`` pins the hedge-ratio drift (e.g. 0).

    ``level0`` is the intercept of the UNcentred relation y = beta0 x + level0; with centring (x -> x - c) the
    level state starts at level0 + beta0 c, so both describe the same line.
    """
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    c = first_finite(x) if center == "first" else (0.0 if center is None else float(center))
    x = x - c
    level0 = level0 + beta0 * c
    s = y - beta0 * x - level0
    vs = float(np.nanvar(s)) if np.isfinite(s).sum() > 2 else 1e-3
    vds = float(np.nanvar(np.diff(s))) if np.isfinite(s).sum() > 3 else 1e-4
    specs = [Param("phi", 0.9, "tanh"), Param("q_level", vds * 0.1, "log"), Param("q_m", vds * 0.5, "log"),
             Param("h", vds * 0.1, "log")]
    if fix_q_beta is None:
        specs.insert(1, Param("q_beta", 1e-6, "log"))

    def unpack(u):
        th = to_natural(u, specs)
        d = dict(zip([sp.name for sp in specs], th))
        d.setdefault("q_beta", float(fix_q_beta or 0.0))
        return d

    def nll(u):
        d = unpack(u)
        if not abs(d["phi"]) < 0.9999:
            return np.inf
        return -pci_loglik(y, x, d["phi"], d["q_beta"], d["q_level"], d["q_m"], d["h"], beta0, level0, P_beta0,
                           P_level0, burn)

    base = {"phi": 0.9, "q_beta": 1e-6, "q_level": vds * 0.1, "q_m": vds * 0.5, "h": vds * 0.1}
    alts = [{"phi": 0.98, "q_beta": 1e-7, "q_level": vds * 0.01, "q_m": vds * 0.8, "h": vds * 0.05},
            {"phi": 0.6, "q_beta": 1e-5, "q_level": vds * 0.3, "q_m": vds * 0.3, "h": vds * 0.3},
            {"phi": 0.95, "q_beta": 1e-8, "q_level": min(vds, vs) * 1e-3, "q_m": vds, "h": vds * 0.01}]
    extra = [[alt[sp.name] for sp in specs] for alt in alts]
    nobs = int(np.sum(np.isfinite(y) & np.isfinite(x))) - burn
    res = fit(nll, specs, nobs, extra_starts=extra)
    # report all five natural parameters in a fixed order
    full = unpack(res.u)
    names = list(PCI_NAMES)
    se_map = dict(zip(res.names, res.se))
    res.names = names
    res.params = np.array([full[k] for k in names])
    res.se = np.array([se_map.get(k, np.nan) for k in names])
    res.starts.append({"center": c, "level0_centred": level0})
    return res


def pci_r2_mr(phi: float, q_m: float, q_level: float) -> float:
    """Share of the variance of spread CHANGES due to the mean-reverting part (Clegg & Krauss's R^2_MR):
    Var(dm) = 2 q_m / (1 + phi), Var(dl) = q_level."""
    vm = 2.0 * q_m / (1.0 + phi)
    return vm / (vm + q_level) if (vm + q_level) > 0 else float("nan")


def grid_search_1d(f, lo: float, hi: float, n: int = 25, log: bool = True):
    """Evaluate f on a grid then polish with bounded scalar minimisation (used for profile likelihoods)."""
    xs = np.logspace(np.log10(lo), np.log10(hi), n) if log else np.linspace(lo, hi, n)
    vals = np.array([f(v) for v in xs])
    i = int(np.nanargmin(vals))
    a = xs[max(0, i - 1)]
    b = xs[min(n - 1, i + 1)]
    if log:
        r = optimize.minimize_scalar(lambda u: f(10 ** u), bounds=(np.log10(a), np.log10(b)), method="bounded")
        return 10 ** r.x, r.fun, xs, vals
    r = optimize.minimize_scalar(f, bounds=(a, b), method="bounded")
    return r.x, r.fun, xs, vals
