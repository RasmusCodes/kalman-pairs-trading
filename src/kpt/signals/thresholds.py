"""Entry / exit thresholds on a z-score.

fixed     enter when |z| >= entry, exit when z crosses back inside +/- exit, stop at |z| >= stop
vol       entry and stop scaled by max(1, sigma_EWMA(z) / sigma_formation(z)): when the signal is noisier than in the
          formation window, demand a larger deviation (volatility-adjusted threshold)
adaptive  cost-aware: the move from entry back to the exit level must pay ``cost_mult`` times the round-trip cost,
              (z_entry - z_exit) * spread_sd / (1 + |beta|) >= cost_mult * c_roundtrip
          so the entry level adapts to the current spread volatility, hedge ratio and trading costs:
              entry_t = max(entry, exit + cost_mult * c_rt * (1 + |beta_t|) / spread_sd_t)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class ThresholdRule:
    kind: str = "fixed"
    entry: float = 2.0
    exit: float = 0.5
    stop: float = 4.0
    max_hold: int = 60
    cost_mult: float = 2.0

    def levels(self, z_mult: float = 1.0, spread_sd: float = np.nan, beta: float = np.nan,
               rt_cost: float = 0.0) -> tuple[float, float, float]:
        """(entry, exit, stop) in z units at one point in time."""
        if self.kind == "fixed":
            return self.entry, self.exit, self.stop
        if self.kind == "vol":
            m = max(1.0, float(z_mult)) if np.isfinite(z_mult) else 1.0
            return self.entry * m, self.exit, self.stop * m
        if self.kind == "adaptive":
            if not (np.isfinite(spread_sd) and spread_sd > 0 and np.isfinite(beta)):
                return np.inf, self.exit, self.stop
            need = self.exit + self.cost_mult * rt_cost * (1.0 + abs(beta)) / spread_sd
            e = max(self.entry, need)
            return e, self.exit, max(self.stop, e + (self.stop - self.entry))
        raise ValueError(self.kind)

    def as_dict(self) -> dict:
        return asdict(self)
