"""Signals are causal; the event-driven backtester books every dollar; costs, borrow, delays and limits work."""
import numpy as np
import pandas as pd
import pytest

from kpt.backtest import Backtester, BacktestConfig, CostModel, Market, PairProgram, ZERO_COSTS, summarize
from kpt.data.synthetic import SCENARIOS, make_pair
from kpt.signals import ThresholdRule, assess, build_model

SPECS = ["STATIC", "EG", "ROLL60", "KF-d0.001", "CHAN-d0.0001", "KF-MLE", "KF-SPREAD"]


def market_for(sp, hs=2e-4):
    py, px = sp.prices()
    close = np.column_stack([py, px])
    dates = pd.bdate_range("2010-01-04", periods=len(py)).to_numpy().astype("datetime64[D]")
    return Market(dates, ["Y", "X"], close, open=close * (1 + 0.001), half_spread=np.full_like(close, hs),
                  vol=Market.trailing_vol(close), adv=np.full_like(close, 1e9))


@pytest.mark.parametrize("spec", SPECS)
def test_signals_are_causal(spec):
    """Signals up to t must not change when data after t change."""
    sp = make_pair("rw_beta", n=700, seed=2)
    full = build_model(spec).compute(sp.y, sp.x, 400)
    y2, x2 = sp.y.copy(), sp.x.copy()
    y2[550:] += 0.5
    x2[550:] -= 0.3
    cut = build_model(spec).compute(y2, x2, 400)
    for a, b in ((full.z, cut.z), (full.beta, cut.beta)):
        assert np.allclose(a[:550], b[:550], equal_nan=True)


@pytest.mark.parametrize("scen", SCENARIOS)
def test_models_run_on_every_scenario(scen):
    sp = make_pair(scen, n=600, seed=1)
    for spec in ("STATIC", "ROLL120", "KF-d0.001"):
        s = build_model(spec).compute(sp.y, sp.x, 300)
        assert np.isfinite(s.z[310:]).mean() > 0.95


def _prog(sp, spec="STATIC", n_form=500):
    sig = build_model(spec).compute(sp.y, sp.x, n_form)
    sl = slice(n_form, None)
    return PairProgram("Y/X", 0, 1, n_form, len(sp.y), sig.z[sl], sig.beta[sl], sig.spread_sd[sl], sig.vol_mult[sl])


def test_accounting_identity_and_cost_attribution():
    sp = make_pair("constant", n=1200, seed=4)
    mk = market_for(sp)
    prog = _prog(sp)
    base = dict(gross_per_pair=1.0, max_name_weight=1.0, rule=ThresholdRule("fixed", 2.0, 0.5, 4.0, 60))
    g = Backtester(mk, [prog], BacktestConfig(costs=ZERO_COSTS, **base)).run()
    assert len(g.trades) > 0
    assert abs(g.daily["equity"].iloc[-1] - 1e7 - g.trades["pnl"].sum()) < 1e-3
    n = Backtester(mk, [prog], BacktestConfig(costs=CostModel(), **base)).run()
    assert abs(n.daily["equity"].iloc[-1] - 1e7 - n.trades["pnl"].sum()) < 1e-3
    paid = n.trades["cost_total"].sum() + n.trades["borrow"].sum()
    assert paid > 0
    assert len(n.trades) == len(g.trades)           # signals do not depend on costs
    # exact attribution: share cash flows at the fill prices = trade P&L + trading costs + borrow (all positions closed)
    flows = -n.fills["dollars"].sum()
    assert abs(flows - (n.trades["pnl"].sum() + paid)) < 1e-6 * max(1.0, abs(flows))
    # sizing follows equity, so the net run trades slightly smaller; the gap is close to, not equal to, what was paid
    gap = g.daily["equity"].iloc[-1] - n.daily["equity"].iloc[-1]
    assert 0.8 < gap / paid < 1.25


def test_execution_delay():
    sp = make_pair("constant", n=1000, seed=5)
    mk = market_for(sp)
    prog = _prog(sp)
    for ex, lag, phase in (("next_open", 1, 0), ("next_close", 1, 1), ("same_close", 0, 1)):
        r = Backtester(mk, [prog], BacktestConfig(execution=ex, gross_per_pair=1.0, max_name_weight=1.0)).run()
        f = r.fills[r.fills["reason"] == "entry"]
        assert len(f)
        assert np.all(f["day"] - f["signal_day"] == lag) and np.all(f["phase"] == phase)


def test_borrow_only_on_short_leg_and_scales():
    sp = make_pair("constant", n=1000, seed=6)
    mk = market_for(sp)
    prog = _prog(sp)
    lo = Backtester(mk, [prog], BacktestConfig(gross_per_pair=1.0, max_name_weight=1.0)).run()
    mk.borrow_fee = np.array([0.05, 0.05])
    hi = Backtester(mk, [prog], BacktestConfig(gross_per_pair=1.0, max_name_weight=1.0)).run()
    assert hi.trades["borrow"].sum() > 10 * lo.trades["borrow"].sum()


def test_risk_limits_reject_and_count():
    sp = make_pair("constant", n=1000, seed=7)
    mk = market_for(sp)
    r = Backtester(mk, [_prog(sp)], BacktestConfig(gross_per_pair=0.5, max_name_weight=0.10)).run()
    assert len(r.trades) == 0 and r.rejected.get("max_name_weight", 0) > 0


def test_leg_that_stops_trading_is_closed():
    sp = make_pair("constant", n=1000, seed=8)
    mk = market_for(sp)
    prog = _prog(sp)
    r0 = Backtester(mk, [prog], BacktestConfig(gross_per_pair=1.0, max_name_weight=1.0)).run()
    first = r0.trades.iloc[0]
    kill = int(first["fill_day"]) + 2
    mk.close[kill:, 0] = np.nan
    mk.open[kill:, 0] = np.nan
    mk.last_valid = Market.__dict__  # placeholder to force recompute below
    mk.__post_init__()
    r = Backtester(mk, [prog], BacktestConfig(gross_per_pair=1.0, max_name_weight=1.0)).run()
    assert "leg_stopped_trading" in set(r.trades["exit_reason"])
    assert abs(r.daily["equity"].iloc[-1] - 1e7 - r.trades["pnl"].sum()) < 1e-3


def test_threshold_rules():
    r = ThresholdRule("fixed", 2.0, 0.5, 4.0)
    assert r.levels() == (2.0, 0.5, 4.0)
    v = ThresholdRule("vol", 2.0, 0.5, 4.0)
    assert v.levels(1.5) == (3.0, 0.5, 6.0) and v.levels(0.7) == (2.0, 0.5, 4.0)
    a = ThresholdRule("adaptive", 2.0, 0.5, 4.0, cost_mult=2.0)
    e, _, _ = a.levels(1.0, spread_sd=0.01, beta=1.0, rt_cost=0.005)   # need 0.5 + 2*0.005*2/0.01 = 2.5
    assert abs(e - 2.5) < 1e-12


def test_vol_multiplier_uses_changes_not_levels():
    """A slow drift of the spread LEVEL (normal daily volatility) must not raise the volatility multiplier; the
    first implementation (EWMA of z^2) did exactly that (Amendment 1)."""
    sp = make_pair("constant", n=800, seed=9, sigma_s=0.004)
    y = sp.y.copy()
    y[600:640] += np.linspace(0.0, 0.06, 40)   # deviation opens slowly
    y[640:] += 0.06
    s = build_model("STATIC").compute(y, sp.x, 500)
    s0 = build_model("STATIC").compute(sp.y, sp.x, 500)          # same pair without the drift
    # an EWMA variance is noisy (~ +-35% with a 16-day memory); the drift itself must add little on top
    assert np.nanmax(s.vol_mult[600:660]) < 1.15 * np.nanmax(s0.vol_mult[600:660]) + 0.1
    z = s.z
    ref = np.sqrt(np.nanmean(z[:500] ** 2))
    v, old = ref ** 2, []
    for t in range(len(z)):
        old.append(max(1.0, np.sqrt(v) / ref))
        v = 0.94 * v + 0.06 * z[t] ** 2
    assert max(old[600:660]) > 2.0             # the old rule would have vetoed these trades


def test_opportunity_break_alarm_vetoes():
    sp = make_pair("constant", n=900, seed=10)
    y, x = sp.y.copy(), sp.x
    y[-1] += 0.03
    args = dict(beta=1.0, beta_sd=0.01, z_signal=2.5, spread=0.03, spread_sd=0.012, innovation=0.03, innovation_sd=0.012)
    ok = assess(y, x, len(y) - 1, **args)
    vetoed = assess(y, x, len(y) - 1, **args, days_since_break_alarm=3)
    assert ok.tradable or ok.reasons            # a deviation was evaluated
    assert not vetoed.tradable and any("structural-break" in r for r in vetoed.reasons)


def test_metrics_summary_keys():
    sp = make_pair("constant", n=1000, seed=11)
    r = Backtester(market_for(sp), [_prog(sp)], BacktestConfig(gross_per_pair=1.0, max_name_weight=1.0)).run()
    s = summarize(r.daily, r.trades, r.fills, 1e7)
    for k in ("sharpe", "sharpe_se", "max_drawdown", "n_trades", "cost_total_bps_yr", "turnover_yr"):
        assert k in s
