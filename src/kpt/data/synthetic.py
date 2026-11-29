"""Synthetic pairs whose true hedge ratio, spread and break dates are known.

All series are LOG prices. x follows a random walk with drift; y = alpha_t + beta_t x_t + spread_t, where the
pieces are chosen per scenario:

    constant     beta constant, spread AR(1)                      (cointegrated; static OLS is the right model)
    rw_beta      beta a random walk, spread AR(1)                  (Kalman's home ground)
    break        beta jumps at t_break, spread AR(1)               (a regime change the hedge should adapt to)
    breakdown    cointegration dies at t_break: spread becomes a random walk (a relationship that is GONE)
    partial      spread = AR(1) + random walk (partial cointegration)
    sine         beta oscillates slowly (smooth, deterministic drift)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SyntheticPair:
    scenario: str
    y: np.ndarray
    x: np.ndarray
    beta: np.ndarray
    alpha: np.ndarray
    spread: np.ndarray
    break_index: int | None
    params: dict = field(default_factory=dict)

    def prices(self):
        """Price levels (for the backtester) from the log series."""
        return np.exp(self.y), np.exp(self.x)


def make_pair(scenario: str = "constant", n: int = 1500, *, seed: int | None = 0, beta0: float = 1.0,
              alpha0: float = 0.0, x0: float = 4.0, sigma_x: float = 0.015, drift_x: float = 0.0002,
              phi: float = 0.95, sigma_s: float = 0.006, q_beta: float = 0.002, beta_jump: float = 0.3,
              t_break: int | None = None, sigma_rw: float = 0.002, sigma_eps: float = 0.0) -> SyntheticPair:
    rng = np.random.default_rng(seed)
    x = x0 + np.cumsum(drift_x + sigma_x * rng.standard_normal(n))
    beta = np.full(n, beta0)
    alpha = np.full(n, alpha0)
    tb = None
    m = np.zeros(n)
    e = rng.standard_normal(n)
    for t in range(1, n):
        m[t] = phi * m[t - 1] + sigma_s * e[t]
    spread = m.copy()
    if scenario == "constant":
        pass
    elif scenario == "rw_beta":
        beta = beta0 + np.cumsum(np.r_[0.0, q_beta * rng.standard_normal(n - 1)])
    elif scenario == "break":
        tb = t_break or n // 2
        beta = np.where(np.arange(n) >= tb, beta0 + beta_jump, beta0)
        # keep the fitted level continuous at the break: alpha adjusts so y does not jump mechanically
        alpha = np.where(np.arange(n) >= tb, alpha0 - beta_jump * x[tb], alpha0)
    elif scenario == "breakdown":
        tb = t_break or n // 2
        rw = np.zeros(n)
        steps = sigma_s * rng.standard_normal(n)
        for t in range(tb, n):
            rw[t] = rw[t - 1] + steps[t]
        spread = np.where(np.arange(n) >= tb, m[tb - 1] + rw, m)
    elif scenario == "partial":
        spread = m + np.cumsum(np.r_[0.0, sigma_rw * rng.standard_normal(n - 1)])
    elif scenario == "sine":
        beta = beta0 + 0.3 * np.sin(2 * np.pi * np.arange(n) / max(n / 2, 1))
    else:
        raise ValueError(scenario)
    y = alpha + beta * x + spread + (sigma_eps * rng.standard_normal(n) if sigma_eps > 0 else 0.0)
    return SyntheticPair(scenario, y, x, beta, alpha, spread, tb,
                         {"n": n, "seed": seed, "phi": phi, "sigma_s": sigma_s, "q_beta": q_beta,
                          "beta_jump": beta_jump, "sigma_x": sigma_x, "sigma_rw": sigma_rw, "sigma_eps": sigma_eps})


SCENARIOS = ("constant", "rw_beta", "break", "breakdown", "partial", "sine")
