"""Transaction-cost model (all costs are paid in cash at the fill; borrow accrues daily).

One-way cost of trading D dollars of a stock:
    half-spread     D * h_t * spread_mult                h_t = (ask - bid) / (2 mid), point-in-time estimate
    slippage        D * slippage_bps / 1e4               fixed allowance for timing and queue position
    market impact   D * Y * sigma_t * sqrt(D / ADV_t)    square-root law (Y ~ 0.5; sigma = daily vol)
    commission      max(min_ticket, per_share * D / raw_price), or bps when no raw price is known
Short borrow: fee_annual / 252 * |short market value| per day, scaled by ``borrow_mult``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class CostModel:
    spread_mult: float = 1.0
    fixed_half_spread: float | None = None     # overrides quotes when set (fraction, e.g. 0.0002 = 2 bp)
    slippage_bps: float = 1.0
    impact_coef: float = 0.5
    commission_per_share: float = 0.005
    commission_min: float = 1.0
    commission_bps_fallback: float = 0.5
    borrow_mult: float = 1.0
    default_half_spread: float = 0.0005        # used when no quote estimate exists
    default_vol: float = 0.02
    default_adv: float = 5e7

    def one_way(self, dollars: float, half_spread: float, vol: float, adv: float, raw_price: float) -> dict:
        D = abs(float(dollars))
        if D == 0.0:
            return {"spread": 0.0, "slippage": 0.0, "impact": 0.0, "commission": 0.0}
        h = self.fixed_half_spread if self.fixed_half_spread is not None else (
            half_spread if np.isfinite(half_spread) and half_spread > 0 else self.default_half_spread)
        sig = vol if np.isfinite(vol) and vol > 0 else self.default_vol
        A = adv if np.isfinite(adv) and adv > 0 else self.default_adv
        if np.isfinite(raw_price) and raw_price > 0:
            com = max(self.commission_min, self.commission_per_share * D / raw_price)
        else:
            com = D * self.commission_bps_fallback / 1e4
        return {"spread": D * h * self.spread_mult, "slippage": D * self.slippage_bps / 1e4,
                "impact": D * self.impact_coef * sig * np.sqrt(D / A), "commission": com}

    def one_way_rate(self, half_spread: float, vol: float = np.nan, adv: float = np.nan, dollars: float = 1e5,
                     raw_price: float = np.nan) -> float:
        c = self.one_way(dollars, half_spread, vol, adv, raw_price)
        return sum(c.values()) / dollars

    def scaled(self, k: float) -> "CostModel":
        """All trading costs and borrow multiplied by k (cost sensitivity runs)."""
        d = asdict(self)
        d["spread_mult"] *= k
        d["slippage_bps"] *= k
        d["impact_coef"] *= k
        d["commission_per_share"] *= k
        d["commission_min"] *= k
        d["commission_bps_fallback"] *= k
        d["borrow_mult"] *= k
        if d["fixed_half_spread"] is not None:
            d["fixed_half_spread"] *= k
        return CostModel(**d)

    def as_dict(self) -> dict:
        return asdict(self)


ZERO_COSTS = CostModel(spread_mult=0.0, slippage_bps=0.0, impact_coef=0.0, commission_per_share=0.0,
                       commission_min=0.0, commission_bps_fallback=0.0, borrow_mult=0.0)
