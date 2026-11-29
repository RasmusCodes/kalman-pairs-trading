"""Ornstein-Uhlenbeck spreads: estimation, half-life, convergence probabilities and holding times.

Continuous model   dS = kappa (mu - S) dt + sigma dW.
Sampled daily, it is exactly an AR(1):  S_t = c + phi S_{t-1} + u_t,  phi = exp(-kappa),  mu = c / (1 - phi),
Var(u) = sigma^2 (1 - phi^2) / (2 kappa).  Stationary s.d. sigma_s = sigma / sqrt(2 kappa) = sd(u)/sqrt(1 - phi^2).
Half-life: the expected deviation halves after ln 2 / kappa = -ln 2 / ln phi days.

Work in z units, z = (S - mu) / sigma_s, so that dz = -kappa z dt + sqrt(2 kappa) dW (stationary variance 1).

Convergence probability (no time limit, continuous monitoring). A short-spread trade opened at z0 > 0 closes at
z_exit < z0 (convergence) or z_stop > z0 (stop loss). The generator L f = kappa (f'' - z f') has scale density
s'(z) = exp(z^2 / 2), so

    P(exit before stop | z0) = [S(z_stop) - S(z0)] / [S(z_stop) - S(z_exit)],   S(z) = int_0^z e^{u^2/2} du
                             = [erfi(z_stop/sqrt2) - erfi(z0/sqrt2)] / [erfi(z_stop/sqrt2) - erfi(z_exit/sqrt2)]

which does not depend on kappa: speed changes WHEN the barrier is hit, not WHICH one.

Daily monitoring with a horizon (what a daily trader actually faces) is solved on a grid with the exact AR(1)
transition z' | z ~ N(phi z, 1 - phi^2): for h days left,
    P_h(z) = P(z' <= z_exit) + int_{interior} P_{h-1}(z') p(z'|z) dz'
and the same recursion gives the expected holding time and the expected z at the close of the trade (so the
expected P&L includes the overshoot past the exit level). Assumptions are explicit: the spread IS an OU with known
parameters, the hedge ratio is frozen at entry, Gaussian shocks, no structural break. Each is often false.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erfi
from scipy.stats import norm

from .ols import ols

LN2 = float(np.log(2.0))


@dataclass
class OUFit:
    phi: float
    c: float
    sigma_u: float
    mu: float
    kappa: float
    sigma_stat: float
    half_life: float
    se_phi: float
    nobs: int
    half_life_lo: float
    half_life_hi: float

    def as_dict(self) -> dict:
        return {k: float(v) for k, v in self.__dict__.items()}


def half_life_from_phi(phi: float) -> float:
    if not np.isfinite(phi) or phi <= 0.0:
        return float("nan")
    if phi >= 1.0:
        return float("inf")
    return -LN2 / np.log(phi)


def fit_ou(s) -> OUFit:
    s = np.asarray(s, float)
    s = s[np.isfinite(s)]
    r = ols(s[1:], s[:-1], add_const=True)
    c, phi = float(r.params[0]), float(r.params[1])
    su = float(np.sqrt(r.sigma2))
    se = float(r.se[1])
    if 0.0 < phi < 1.0:
        kappa = -np.log(phi)
        mu = c / (1.0 - phi)
        sig_stat = su / np.sqrt(1.0 - phi * phi)
    else:
        kappa, mu, sig_stat = float("nan"), float("nan"), float("nan")
    hl = half_life_from_phi(phi)
    lo = half_life_from_phi(phi - 1.96 * se)
    hi = half_life_from_phi(phi + 1.96 * se)
    return OUFit(phi, c, su, mu, float(kappa), float(sig_stat), hl, se, len(s) - 1, lo, hi)


def p_converge(z0: float, z_exit: float, z_stop: float) -> float:
    """P(hit z_exit before z_stop) for a continuously monitored stationary OU in z units (any orientation)."""
    S = lambda z: erfi(z / np.sqrt(2.0))  # noqa: E731
    den = S(z_stop) - S(z_exit)
    return float((S(z_stop) - S(z0)) / den)


def expected_exit_time_continuous(z0: float, z_exit: float, z_stop: float, kappa: float, ngrid: int = 4001) -> float:
    """E[first hitting time of {z_exit, z_stop}] in days: solve kappa (w'' - z w') = -1, w = 0 at both barriers."""
    lo, hi = min(z_exit, z_stop), max(z_exit, z_stop)
    z = np.linspace(lo, hi, ngrid)
    h = z[1] - z[0]
    zi = z[1:-1]
    # kappa [ (w+ - 2w + w-)/h^2 - z (w+ - w-)/(2h) ] = -1
    lower = kappa * (1.0 / h ** 2 + zi / (2 * h))
    diag = kappa * (-2.0 / h ** 2) * np.ones_like(zi)
    upper = kappa * (1.0 / h ** 2 - zi / (2 * h))
    n = len(zi)
    ab = np.zeros((3, n))
    ab[0, 1:] = upper[:-1]
    ab[1] = diag
    ab[2, :-1] = lower[1:]
    from scipy.linalg import solve_banded
    w = solve_banded((1, 1), ab, -np.ones(n))
    return float(np.interp(z0, zi, w))


@dataclass
class DailyExit:
    p_exit: float          # convergence (z crosses the exit level at a daily close) within the horizon
    p_stop: float          # stop level crossed first
    p_timeout: float       # neither within the horizon
    expected_days: float   # E[min(tau, horizon)]
    expected_z_close: float  # E[z when the trade is closed] (exit overshoot / stop gap / time-out level)


def daily_exit_probabilities(z0: float, z_exit: float, z_stop: float, phi: float, horizon: int,
                             ngrid: int = 801) -> DailyExit:
    """Daily-monitored barrier problem for the AR(1) z_{t+1} = phi z_t + sqrt(1 - phi^2) e_t.

    Orientation-free: for a long-spread trade pass negative levels (z0 < 0, z_exit > z0, z_stop < z0).
    """
    if z_exit > z0:   # mirror a long-spread trade into the short-spread orientation
        r = daily_exit_probabilities(-z0, -z_exit, -z_stop, phi, horizon, ngrid)
        return DailyExit(r.p_exit, r.p_stop, r.p_timeout, r.expected_days, -r.expected_z_close)
    sd = np.sqrt(max(1e-12, 1.0 - phi * phi))
    z = np.linspace(z_exit, z_stop, ngrid)
    w = np.full(ngrid, z[1] - z[0])
    w[0] = w[-1] = 0.5 * (z[1] - z[0])
    mean = phi * z
    # transition densities interior->interior (trapezoid weights) and tail masses
    dens = norm.pdf((z[None, :] - mean[:, None]) / sd) / sd * w[None, :]
    a = (z_exit - mean) / sd
    b = (z_stop - mean) / sd
    p_lo = norm.cdf(a)                         # crossed exit (z' <= z_exit)
    p_hi = norm.sf(b)                          # crossed stop (z' >= z_stop)
    ez_lo = mean * p_lo - sd * norm.pdf(a)     # E[z' 1{z' <= z_exit}]
    ez_hi = mean * p_hi + sd * norm.pdf(b)     # E[z' 1{z' >= z_stop}]
    P_exit = np.zeros(ngrid)
    P_stop = np.zeros(ngrid)
    Tm = np.zeros(ngrid)
    Gz = z.copy()                              # with 0 days left the trade closes at the current z
    for _ in range(int(horizon)):
        P_exit = p_lo + dens @ P_exit
        P_stop = p_hi + dens @ P_stop
        Tm = 1.0 + dens @ Tm
        Gz = ez_lo + ez_hi + dens @ Gz
    pe = float(np.interp(z0, z, P_exit))
    ps = float(np.interp(z0, z, P_stop))
    return DailyExit(pe, ps, max(0.0, 1.0 - pe - ps), float(np.interp(z0, z, Tm)), float(np.interp(z0, z, Gz)))


def simulate_daily_exit(z0, z_exit, z_stop, phi, horizon, n_paths=20000, rng=None) -> DailyExit:
    """Monte Carlo check of ``daily_exit_probabilities`` (short-spread orientation: z_exit < z0 < z_stop)."""
    rng = np.random.default_rng(rng)
    sd = np.sqrt(1.0 - phi * phi)
    z = np.full(n_paths, float(z0))
    alive = np.ones(n_paths, bool)
    out = np.zeros(n_paths, int)          # 1 exit, 2 stop
    days = np.zeros(n_paths)
    zc = np.full(n_paths, np.nan)
    for t in range(1, horizon + 1):
        z = np.where(alive, phi * z + sd * rng.standard_normal(n_paths), z)
        ex = alive & (z <= z_exit)
        st = alive & (z >= z_stop)
        out[ex], out[st] = 1, 2
        days[ex | st] = t
        zc[ex | st] = z[ex | st]
        alive &= ~(ex | st)
    days[alive] = horizon
    zc[alive] = z[alive]
    return DailyExit(float(np.mean(out == 1)), float(np.mean(out == 2)), float(np.mean(out == 0)),
                     float(days.mean()), float(zc.mean()))
