"""Hedge-ratio models: static OLS, rolling OLS, Engle-Granger, Kalman (three parametrisations).

Each model has one entry point::

    sig = model.compute(y, x, n_form)

``y`` and ``x`` are log prices (y = leg A, x = hedge leg B) covering the formation window followed by the trading
window. Parameters are estimated on ``y[:n_form], x[:n_form]`` ONLY; signals are then produced for every t using
data <= t (the Kalman filters and rolling windows simply keep running). Nothing in a signal at t depends on t+1.

Conventions for a pair (log prices): holding +$1 of A and -$beta of B earns, over a short interval, approximately
dy - beta dx: beta is the DOLLAR hedge ratio. The spread s_t = y_t - alpha_t - beta_t x_t is a statistical residual;
what a trader earns is the P&L of the shares actually held (the backtester computes that, not the spread).

z-scores
* static / Engle-Granger  z_t = (y_t - a - b x_t) / s_form              fixed formation estimates
* rolling OLS             z_t = (y_t - a_{t-1} - b_{t-1} x_t) / s_{t-1}  one-step-ahead residual
* Kalman hedge (KF)       z_t = v_t / sqrt(F_t)                          standardised innovation (Chan 2013)
* Kalman spread (PCI)     z_t = m_{t|t} / sd_stat(m)                     filtered mean-reverting component
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..ssm.fast import chan_q, dynreg_filter, first_finite, fit_dynreg, fit_pci, pci_filter, pci_r2_mr
from ..stats.ols import rolling_ols, simple_ols
from ..stats.ou import fit_ou
from ..stats.unitroot import engle_granger


@dataclass
class Signals:
    beta: np.ndarray
    alpha: np.ndarray
    spread: np.ndarray        # deviation in log-price units (what the z-score standardises)
    spread_sd: np.ndarray     # the standardiser (uncertainty of the spread)
    z: np.ndarray
    beta_sd: np.ndarray
    innov: np.ndarray         # one-step-ahead prediction error of y_t
    innov_sd: np.ndarray
    info: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    @property
    def vol_mult(self) -> np.ndarray:
        return self.extra.get("vol_mult", np.ones_like(self.z))


def _ewma_vol_mult(z: np.ndarray, n_form: int, lam: float = 0.94) -> np.ndarray:
    """max(1, sigma_EWMA(dz) / sigma_formation(dz)) from DAILY CHANGES of the z-score, using data up to t-1.

    Changes, not levels: for a static or rolling spread z measures how far the spread is from its mean, so an EWMA
    of z^2 rises exactly when a deviation opens (it would veto the trades it is meant to scale). The variance of
    dz measures how volatile the spread currently is relative to the formation window. (Amendment 1 of
    docs/PREREGISTRATION.md; the first implementation used z^2.)
    """
    n = len(z)
    dz = np.diff(z, prepend=np.nan)
    out = np.ones(n)
    df = dz[:n_form]
    df = df[np.isfinite(df)]
    ref = np.sqrt(np.mean(df ** 2)) if len(df) > 20 else 1.0
    v = ref * ref
    for t in range(n):
        if t >= n_form:
            out[t] = max(1.0, np.sqrt(v) / ref) if ref > 0 else 1.0
        d = dz[t]
        if np.isfinite(d):
            v = lam * v + (1.0 - lam) * d * d
    return out


def _frozen_spread_ou(y, x, n_form, beta, alpha):
    s = y[:n_form] - alpha - beta * x[:n_form]
    try:
        f = fit_ou(s)
        return {"phi": f.phi, "half_life": f.half_life, "sigma_stat": f.sigma_stat, "mu": f.mu}
    except Exception:  # noqa: BLE001
        return {"phi": np.nan, "half_life": np.nan, "sigma_stat": np.nan, "mu": np.nan}


class HedgeModel:
    name = "base"
    family = "base"

    def compute(self, y, x, n_form: int) -> Signals:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name, "family": self.family}


class StaticOLS(HedgeModel):
    """Hedge ratio and spread mean/s.d. estimated once on the formation window, frozen for trading."""
    family = "static"

    def __init__(self, name: str = "STATIC"):
        self.name = name

    def compute(self, y, x, n_form):
        y = np.asarray(y, float)
        x = np.asarray(x, float)
        a, b, sd, _ = simple_ols(y[:n_form], x[:n_form])
        n = len(y)
        r = y[:n_form] - a - b * x[:n_form]
        ok = np.isfinite(r)
        se_b = sd / np.sqrt(np.sum((x[:n_form][ok] - np.mean(x[:n_form][ok])) ** 2))
        spread = y - a - b * x
        z = spread / sd
        sig = Signals(np.full(n, b), np.full(n, a), spread, np.full(n, sd), z, np.full(n, se_b), spread,
                      np.full(n, sd), info={"alpha": a, "beta": b, "resid_sd": sd, "beta_se": se_b,
                                            **_frozen_spread_ou(y, x, n_form, b, a)})
        sig.extra["vol_mult"] = _ewma_vol_mult(z, n_form)
        return sig


class EngleGrangerModel(StaticOLS):
    """Static cointegrating regression plus the Engle-Granger test on the formation window."""
    family = "engle_granger"

    def __init__(self, name: str = "EG", p_max: float = 0.05):
        self.name = name
        self.p_max = p_max

    def compute(self, y, x, n_form):
        sig = super().compute(y, x, n_form)
        eg = engle_granger(np.asarray(y, float)[:n_form], np.asarray(x, float)[:n_form])
        sig.info.update({"eg_stat": eg.stat, "eg_pvalue": eg.pvalue, "eg_lag": eg.usedlag,
                         "tradable": bool(eg.pvalue < self.p_max)})
        return sig


class RollingOLS(HedgeModel):
    family = "rolling"

    def __init__(self, window: int = 120, name: str | None = None, oos: bool = True):
        self.window = window
        self.oos = oos
        self.name = name or f"ROLL{window}"

    def compute(self, y, x, n_form):
        y = np.asarray(y, float)
        x = np.asarray(x, float)
        n = len(y)
        r = rolling_ols(y, x, self.window, min_periods=max(20, int(0.8 * self.window)))
        a, b, sd = r["alpha"], r["beta"], r["resid_sd"]
        if self.oos:  # use the window that ends at t-1: an out-of-sample, one-step-ahead residual
            a, b, sd = (np.concatenate([[np.nan], v[:-1]]) for v in (a, b, sd))
        spread = y - a - b * x
        z = spread / sd
        # beta standard error inside the window (classical): sd / sqrt(sum (x - xbar)^2)
        xs = np.full(n, np.nan)
        for t in range(n):
            lo = max(0, t - self.window + 1 - (1 if self.oos else 0))
            hi = t + (0 if self.oos else 1)
            w = x[lo:hi]
            w = w[np.isfinite(w)]
            if len(w) > 2:
                xs[t] = np.sqrt(np.sum((w - w.mean()) ** 2))
        b_form, a_form = (b[n_form - 1], a[n_form - 1]) if n_form > 0 else (np.nan, np.nan)
        info = {"window": self.window, "oos": self.oos, "beta_form_end": float(b_form),
                **_frozen_spread_ou(y, x, n_form, float(b_form), float(a_form))}
        sig = Signals(b, a, spread, sd, z, sd / xs, spread, sd, info=info)
        sig.extra["vol_mult"] = _ewma_vol_mult(z, n_form)
        return sig


class KalmanHedge(HedgeModel):
    """Random-walk intercept and hedge ratio (centred regressor), the 'Kalman hedge ratio'.

    mode 'mle'   (q_alpha, q_beta, h) by maximum likelihood on the formation window
    mode 'fixed' q_beta = delta * h_hat, q_alpha = delta_alpha * h_hat with h_hat from formation OLS: the
                 signal-to-noise ratio delta is the single process-noise knob (used for sensitivity grids)
    """
    family = "kalman"

    def __init__(self, mode: str = "mle", delta: float = 1e-4, delta_alpha: float | None = None,
                 name: str | None = None, mle_mode: str = "free"):
        self.mode = mode
        self.delta = delta
        self.delta_alpha = delta if delta_alpha is None else delta_alpha
        self.mle_mode = mle_mode
        self.name = name or ("KF-MLE" if mode == "mle" else f"KF-d{delta:g}")

    def params(self, y, x, n_form):
        yf, xf = y[:n_form], x[:n_form]
        if self.mode == "mle":
            r = fit_dynreg(yf, xf, mode=self.mle_mode)
            d = r.as_dict()
            if "q" in d:
                d = {"q_alpha": d["q"], "q_beta": d["q"], "h": d["h"]}
            d.update({"loglik": r.loglik, "converged": r.converged})
            return d
        _, _, sd, _ = simple_ols(yf, xf)
        h = sd * sd
        return {"q_alpha": self.delta_alpha * h, "q_beta": self.delta * h, "h": h}

    def compute(self, y, x, n_form):
        y = np.asarray(y, float)
        x = np.asarray(x, float)
        p = self.params(y, x, n_form)
        c = first_finite(x[:n_form])
        a0 = first_finite(y[:n_form])
        f = dynreg_filter(y, x - c, p["q_alpha"], p["q_beta"], p["h"], a0=a0, b0=1.0, P0=(1e6, 0.0, 1e6), burn=2)
        beta = f.beta_filt
        alpha = f.alpha_filt - beta * c           # intercept of the uncentred relation y = alpha + beta x
        sd = np.sqrt(f.F)
        z = f.v / sd
        a_end, b_end = float(alpha[n_form - 1]), float(beta[n_form - 1])
        info = {**{k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in p.items()},
                "mode": self.mode, "delta": self.delta if self.mode == "fixed" else p["q_beta"] / p["h"],
                "center": c, **_frozen_spread_ou(y, x, n_form, b_end, a_end)}
        zf = z[:n_form]
        info["innov_phi"] = float(fit_ou(zf[np.isfinite(zf)][2:]).phi) if np.isfinite(zf).sum() > 30 else np.nan
        sig = Signals(beta, alpha, f.v, sd, z, np.sqrt(f.P_filt[:, 2]), f.v, sd, info=info,
                      extra={"alpha_pred": f.alpha_pred - f.beta_pred * c, "beta_pred": f.beta_pred,
                             "K_beta": f.K[:, 1], "loglik_t": f.loglik_t})
        sig.extra["vol_mult"] = _ewma_vol_mult(z, n_form)
        return sig


class KalmanChan(HedgeModel):
    """Textbook structure (Chan 2013): y = alpha + beta x with the intercept at x = 0 (uncentred) and an isotropic
    random walk Vw = delta/(1-delta) I on (alpha, beta).

    Chan's numbers (delta = 1e-4, Ve = 1e-3) are in PRICE units of his ETF example; on log prices they never trade
    (Ve exceeds the spread variance). With ``ve='auto'`` (default) Ve = formation OLS residual variance and
    Vw = delta/(1-delta) * Ve * I, which makes delta a unit-free signal-to-noise ratio. Implemented exactly through
    the centred filter with the transformed process covariance (``chan_q``).
    """
    family = "kalman_chan"

    def __init__(self, delta: float = 1e-4, ve: float | str = "auto", name: str | None = None):
        self.delta = delta
        self.ve = ve
        self.name = name or f"CHAN-d{delta:g}"

    def compute(self, y, x, n_form):
        y = np.asarray(y, float)
        x = np.asarray(x, float)
        if self.ve == "auto":
            _, _, sd, _ = simple_ols(y[:n_form], x[:n_form])
            ve = sd * sd
            q = self.delta / (1.0 - self.delta) * ve
        else:
            ve = float(self.ve)
            q = self.delta / (1.0 - self.delta)
        c = first_finite(x[:n_form])
        qa, qb, qab = chan_q(q, q, c)
        f = dynreg_filter(y, x - c, qa, qb, ve, a0=first_finite(y[:n_form]), b0=1.0, P0=(1e6, 0.0, 1e6),
                          burn=2, q_ab=qab)
        beta = f.beta_filt
        alpha = f.alpha_filt - beta * c
        sd = np.sqrt(f.F)
        z = f.v / sd
        info = {"delta": self.delta, "ve": ve, "ve_mode": str(self.ve), "center": c,
                **_frozen_spread_ou(y, x, n_form, float(beta[n_form - 1]), float(alpha[n_form - 1]))}
        sig = Signals(beta, alpha, f.v, sd, z, np.sqrt(f.P_filt[:, 2]), f.v, sd, info=info)
        sig.extra["vol_mult"] = _ewma_vol_mult(z, n_form)
        return sig


class KalmanSpread(HedgeModel):
    """Partial-cointegration state space: slow RW hedge ratio + RW level + AR(1) spread, all by MLE.

    The trading signal is the filtered AR(1) component m_{t|t} in units of its stationary s.d.; the random-walk
    level absorbs permanent drift that a trader should not expect to come back.
    """
    family = "kalman_spread"

    def __init__(self, name: str = "KF-SPREAD", fix_q_beta: float | None = None):
        self.name = name
        self.fix_q_beta = fix_q_beta

    def compute(self, y, x, n_form):
        y = np.asarray(y, float)
        x = np.asarray(x, float)
        a, b, sd, _ = simple_ols(y[:n_form], x[:n_form])
        r = fit_pci(y[:n_form], x[:n_form], beta0=b, level0=a, fix_q_beta=self.fix_q_beta)
        p = dict(zip(r.names, r.params))
        c = r.starts[-1]["center"]
        lvl0 = r.starts[-1]["level0_centred"]
        f = pci_filter(y, x - c, phi=p["phi"], q_beta=p["q_beta"], q_level=p["q_level"], q_m=p["q_m"], h=p["h"],
                       beta0=b, level0=lvl0, P_beta0=0.25, P_level0=0.25)
        beta = f.state_filt[:, 0]
        level = f.state_filt[:, 1]
        m = f.state_filt[:, 2]
        sd_stat = np.sqrt(p["q_m"] / max(1e-12, 1.0 - p["phi"] ** 2))
        z = m / sd_stat
        alpha = level - beta * c
        hl = -np.log(2.0) / np.log(p["phi"]) if 0 < p["phi"] < 1 else np.inf
        info = {**{k: float(v) for k, v in p.items()}, "half_life": float(hl), "sd_stat": float(sd_stat),
                "r2_mr": float(pci_r2_mr(p["phi"], p["q_m"], p["q_level"])), "loglik": r.loglik,
                "converged": r.converged, "center": c}
        sig = Signals(beta, alpha, m, np.full(len(y), sd_stat), z, np.sqrt(f.var_filt[:, 0]), f.v, np.sqrt(f.F),
                      info=info, extra={"level": level, "m_sd": np.sqrt(f.var_filt[:, 2])})
        sig.extra["vol_mult"] = _ewma_vol_mult(z, n_form)
        return sig


def build_model(spec: str) -> HedgeModel:
    """Model from a short spec string: STATIC, EG, ROLL<L>, KF-MLE, KF-EQ, KF-d<delta>, CHAN-d<delta>, KF-SPREAD."""
    s = spec.upper()
    if s == "STATIC":
        return StaticOLS()
    if s == "EG":
        return EngleGrangerModel()
    if s.startswith("ROLL"):
        return RollingOLS(int(s[4:]))
    if s == "KF-MLE":
        return KalmanHedge("mle")
    if s == "KF-EQ":
        return KalmanHedge("mle", mle_mode="equal", name="KF-EQ")
    if s.startswith("KF-D"):
        return KalmanHedge("fixed", delta=float(spec[4:]), name=spec)
    if s.startswith("CHAN-D"):
        return KalmanChan(delta=float(spec[6:]), name=spec)
    if s == "KF-SPREAD":
        return KalmanSpread()
    raise ValueError(f"unknown model spec {spec!r}")
