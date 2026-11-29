"""Is a residual a tradable opportunity? Per-pair analytics at one point in time.

A z-score of 2.5 is a statistical statement about a residual. It becomes a trade only if, for the position one would
actually HOLD (shares fixed at today's hedge ratio), the spread is expected to come back far enough, soon enough, to
pay spreads, slippage, commission and borrow. This module makes those assumptions explicit:

1. Frozen-hedge spread  s_tau = y_tau - beta_t x_tau  on a trailing window of data <= t.
2. Fit an AR(1)/OU to it: phi, kappa = -ln phi, half-life, mu, sigma_stat.
3. Current deviation in OU units z0 = (s_t - mu) / sigma_stat.
4. Daily-monitored barrier problem (exit at +/- exit level, stop at +/- stop level, time stop after H days):
   P(convergence), P(stop), P(time-out), E[holding days], E[z at close].
5. Expected gross return per $ of gross exposure:  sign * (z0 - E[z_close]) * sigma_stat / (1 + |beta|)
   minus round-trip costs minus borrow on the short leg for the expected holding time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..stats.ou import daily_exit_probabilities, fit_ou, p_converge


@dataclass
class Opportunity:
    beta: float
    beta_sd: float
    spread: float
    spread_sd: float
    z_signal: float
    innovation: float
    innovation_sd: float
    phi: float
    kappa: float
    half_life: float
    z_ou: float
    p_converge: float             # within the horizon, daily monitoring
    p_converge_unbounded: float   # no time limit, continuous monitoring (closed form)
    p_stop: float
    p_timeout: float
    expected_days: float
    expected_gross: float         # per $ gross
    cost_roundtrip: float         # per $ gross
    borrow_cost: float            # per $ gross over the expected holding period
    expected_net: float
    short_leg: str
    shortable: bool
    borrow_fee_annual: float
    tradable: bool
    reasons: list
    warnings: list

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def assess(y, x, t: int, *, beta: float, beta_sd: float, z_signal: float, spread: float, spread_sd: float,
           innovation: float, innovation_sd: float, window: int = 252, exit_z: float = 0.5, stop_z: float = 4.0,
           horizon: int = 60, one_way_cost: tuple[float, float] = (0.0005, 0.0005),
           borrow_fee: tuple[float, float] = (0.0025, 0.0025), shortable: tuple[bool, bool] = (True, True),
           names: tuple[str, str] = ("A", "B"), min_p: float = 0.5, days_since_break_alarm: int | None = None,
           alarm_lookback: int = 21, coint_pvalue: float | None = None) -> Opportunity:
    """``days_since_break_alarm``: trading days since the latest structural-break alarm (None = no alarm). An alarm
    within ``alarm_lookback`` days vetoes the trade: the OU numbers assume the relationship is intact, which is
    exactly what the alarm questions. ``coint_pvalue`` (trailing Engle-Granger) above 0.2 adds a warning."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    lo = max(0, t - window + 1)
    s = y[lo:t + 1] - beta * x[lo:t + 1]
    s = s[np.isfinite(s)]
    reasons = []
    try:
        f = fit_ou(s)
        phi, kappa, hl, mu, sstat = f.phi, f.kappa, f.half_life, f.mu, f.sigma_stat
    except Exception:  # noqa: BLE001
        phi = kappa = hl = mu = sstat = np.nan
    if not (0 < phi < 1) or not np.isfinite(sstat):
        reasons.append("frozen-hedge spread shows no mean reversion on the trailing window (phi >= 1)")
        z0 = np.nan
        de = None
    else:
        z0 = (s[-1] - mu) / sstat
    sign = -1.0 if (np.isfinite(z0) and z0 > 0) else 1.0      # z0 > 0: short the spread (short A, long B)
    short_leg = names[0] if sign < 0 else names[1]
    short_idx = 0 if sign < 0 else 1
    if np.isfinite(z0) and abs(z0) > exit_z:
        zs = np.sign(z0) * stop_z
        ze = np.sign(z0) * exit_z
        if abs(z0) >= stop_z:
            de = None
            reasons.append("deviation already beyond the stop level")
        else:
            de = daily_exit_probabilities(z0, ze, zs, phi, horizon)
    else:
        de = None
        if np.isfinite(z0):
            reasons.append("deviation inside the exit band: nothing to capture")
    w_short = (1.0 if short_idx == 0 else abs(beta)) / (1.0 + abs(beta))
    cost_rt = 2.0 * (one_way_cost[0] * 1.0 + one_way_cost[1] * abs(beta)) / (1.0 + abs(beta))
    if de is not None:
        gross = (z0 - de.expected_z_close) * np.sign(z0) * sstat / (1.0 + abs(beta))
        borrow = borrow_fee[short_idx] * w_short * de.expected_days / 252.0
        net = gross - cost_rt - borrow
        pc, ps, pt, ed = de.p_exit, de.p_stop, de.p_timeout, de.expected_days
        pcu = p_converge(z0, np.sign(z0) * exit_z, np.sign(z0) * stop_z)
    else:
        gross = borrow = net = pc = ps = pt = ed = pcu = np.nan
    ok_short = bool(shortable[short_idx])
    if not ok_short:
        reasons.append(f"short leg {short_leg} assumed not borrowable")
    if np.isfinite(net) and net <= 0:
        reasons.append("expected return does not cover costs and borrow")
    if np.isfinite(pc) and pc < min_p:
        reasons.append(f"P(convergence within {horizon}d) below {min_p:.0%}")
    warnings = []
    alarm = days_since_break_alarm is not None and days_since_break_alarm <= alarm_lookback
    if alarm:
        reasons.append(f"structural-break alarm {days_since_break_alarm} trading days ago: the OU assumptions are in doubt")
    if coint_pvalue is not None and np.isfinite(coint_pvalue) and coint_pvalue > 0.2:
        warnings.append(f"no cointegration evidence on the trailing window (Engle-Granger p = {coint_pvalue:.2f})")
    if np.isfinite(hl) and hl > horizon:
        warnings.append(f"half-life {hl:.0f} days exceeds the {horizon}-day holding limit")
    tradable = bool(np.isfinite(net) and net > 0 and np.isfinite(pc) and pc >= min_p and ok_short and not alarm)
    return Opportunity(float(beta), float(beta_sd), float(spread), float(spread_sd), float(z_signal),
                       float(innovation), float(innovation_sd), float(phi), float(kappa), float(hl), float(z0),
                       float(pc), float(pcu), float(ps), float(pt), float(ed), float(gross), float(cost_rt),
                       float(borrow), float(net), short_leg, ok_short, float(borrow_fee[short_idx]), tradable, reasons,
                       warnings)
