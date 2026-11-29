"""Performance summary of a backtest (daily returns on equity, trade statistics, cost breakdown)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stats.inference import max_drawdown, sharpe, sharpe_se


def summarize(daily: pd.DataFrame, trades: pd.DataFrame, fills: pd.DataFrame | None = None,
              initial_equity: float | None = None, ann: float = 252.0) -> dict:
    r = daily["ret"].to_numpy(float)
    eq = daily["equity"].to_numpy(float)
    years = len(r) / ann
    out = {
        "start": str(daily["date"].iloc[0])[:10], "end": str(daily["date"].iloc[-1])[:10], "days": int(len(r)),
        "ann_return": float(np.mean(r) * ann), "ann_vol": float(np.std(r, ddof=1) * np.sqrt(ann)),
        "sharpe": sharpe(r, ann), "sharpe_se": sharpe_se(r, ann),
        "total_return": float(eq[-1] / (initial_equity or eq[0]) - 1.0),
        "max_drawdown": max_drawdown(np.concatenate([[initial_equity or eq[0]], eq])),
        "avg_gross_leverage": float(np.mean(daily["gross"] / daily["equity"])),
        "time_in_market": float(np.mean(daily["n_open"] > 0)),
        "avg_open_pairs": float(daily["n_open"].mean()),
    }
    neg = r[r < 0]
    out["sortino"] = float(np.mean(r) / np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * np.sqrt(ann)) if len(neg) else np.nan
    out["calmar"] = float(out["ann_return"] / abs(out["max_drawdown"])) if out["max_drawdown"] < 0 else np.nan
    eq_mean = float(np.mean(eq))
    if len(trades):
        out.update({
            "n_trades": int(len(trades)),
            "trades_per_year": float(len(trades) / years) if years > 0 else np.nan,
            "win_rate": float(np.mean(trades["pnl"] > 0)),
            "avg_trade_ret_on_gross": float(trades["ret_on_gross"].mean()),
            "median_holding_days": float(trades["holding_days"].median()) if "holding_days" in trades else np.nan,
            "cost_spread_bps_yr": float(trades["cost_spread"].sum() / eq_mean / years * 1e4),
            "cost_slippage_bps_yr": float(trades["cost_slippage"].sum() / eq_mean / years * 1e4),
            "cost_impact_bps_yr": float(trades["cost_impact"].sum() / eq_mean / years * 1e4),
            "cost_commission_bps_yr": float(trades["cost_commission"].sum() / eq_mean / years * 1e4),
            "borrow_bps_yr": float(trades["borrow"].sum() / eq_mean / years * 1e4),
            "exit_reasons": trades["exit_reason"].value_counts().to_dict() if "exit_reason" in trades else {},
        })
        out["cost_total_bps_yr"] = (out["cost_spread_bps_yr"] + out["cost_slippage_bps_yr"] + out["cost_impact_bps_yr"]
                                    + out["cost_commission_bps_yr"])
    else:
        out.update({"n_trades": 0, "trades_per_year": 0.0, "win_rate": np.nan, "avg_trade_ret_on_gross": np.nan,
                    "median_holding_days": np.nan, "cost_total_bps_yr": 0.0, "borrow_bps_yr": 0.0,
                    "exit_reasons": {}})
    if fills is not None and len(fills):
        out["turnover_yr"] = float(fills["dollars"].abs().sum() / eq_mean / years) if years > 0 else np.nan
    return out
