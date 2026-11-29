"""Event-driven pairs backtester.

Each trading day has two phases, OPEN and CLOSE. Orders sit in a time-ordered queue and are executed when their
execution stamp arrives:

    day t  OPEN   fill orders stamped (t, OPEN)                        [next_open: signals from close t-1]
           CLOSE  fill orders stamped (t, CLOSE)                       [next_close: signals from close t-1]
                  mark to market at the close, accrue short borrow
                  strategies read signals formed from data <= close t and emit orders for
                     (t+1, OPEN)   execution='next_open'   (default: realistic for daily signals)
                     (t+1, CLOSE)  execution='next_close'
                     (t,   CLOSE)  execution='same_close'  (fills at the price that produced the signal:
                                                             a look-ahead illusion, kept only to measure it)

Positions are held in shares, fixed at entry (the hedge ratio is frozen unless ``rebalance_hedge``); P&L is the
mark-to-market of those shares, never the change of a model residual. Costs: half-spread, slippage, square-root
impact and commission per fill; borrow fee on the short leg every day. Risk limits: max concurrent pairs, gross
leverage cap, per-name cap, shortability, stop-loss in z, time stop, max loss per trade, optional exit on a
structural-break alarm, forced exit at the end of each trading window or when a leg stops trading.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..signals.thresholds import ThresholdRule
from .costs import CostModel
from .events import FillEvent, OrderEvent, Phase, SignalEvent, Stamp


@dataclass
class Market:
    dates: np.ndarray
    names: list
    close: np.ndarray                       # (T, A) adjusted close (total-return index)
    open: np.ndarray | None = None          # (T, A) adjusted open
    raw_close: np.ndarray | None = None     # (T, A) unadjusted close, for per-share commissions
    half_spread: np.ndarray | None = None   # (T, A) estimate known at the close of t
    vol: np.ndarray | None = None           # (T, A) trailing daily return s.d. known at t
    adv: np.ndarray | None = None           # (T, A) trailing dollar volume known at t
    borrow_fee: np.ndarray | None = None    # (A,) annual fee
    shortable: np.ndarray | None = None     # (A,)

    def __post_init__(self):
        T, A = self.close.shape
        if self.borrow_fee is None:
            self.borrow_fee = np.full(A, 0.0025)
        if self.shortable is None:
            self.shortable = np.ones(A, bool)
        self.last_valid = _last_valid_index(self.close)

    @staticmethod
    def trailing_vol(close: np.ndarray, window: int = 63) -> np.ndarray:
        r = np.diff(np.log(close), axis=0, prepend=np.nan)
        return pd.DataFrame(r).rolling(window, min_periods=20).std().to_numpy()

    @staticmethod
    def trailing_adv(raw_close: np.ndarray, volume: np.ndarray, window: int = 21) -> np.ndarray:
        return pd.DataFrame(raw_close * volume).rolling(window, min_periods=5).mean().to_numpy()


def _last_valid_index(a: np.ndarray) -> np.ndarray:
    """For each (t, j): index of the last finite value at or before t (-1 if none)."""
    T, A = a.shape
    idx = np.where(np.isfinite(a), np.arange(T)[:, None], -1)
    return np.maximum.accumulate(idx, axis=0)


@dataclass
class PairProgram:
    pair_id: str
    ia: int
    ib: int
    t0: int
    t1: int
    z: np.ndarray
    beta: np.ndarray
    spread_sd: np.ndarray
    vol_mult: np.ndarray | None = None
    alarm: np.ndarray | None = None
    tradable: bool = True
    meta: dict = field(default_factory=dict)


@dataclass
class BacktestConfig:
    initial_equity: float = 10_000_000.0
    execution: str = "next_open"
    gross_per_pair: float = 0.10
    max_pairs: int = 20
    max_gross_leverage: float = 2.0
    max_name_weight: float = 0.10
    rule: ThresholdRule = field(default_factory=ThresholdRule)
    costs: CostModel = field(default_factory=CostModel)
    rebalance_hedge: bool = False
    rebalance_band: float = 0.10
    break_exit: bool = False
    max_loss_frac: float | None = None
    min_beta: float = 0.1
    max_beta: float = 10.0

    def as_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class _PairState:
    status: str = "flat"            # flat | pending_entry | open | pending_exit
    direction: int = 0              # +1 long spread (long A, short B), -1 short spread
    shares: dict = field(default_factory=dict)
    cash: float = 0.0               # cumulative trade cash flows of this pair (incl. costs and borrow)
    entry: dict = field(default_factory=dict)
    costs: dict = field(default_factory=lambda: {"spread": 0.0, "slippage": 0.0, "impact": 0.0, "commission": 0.0})
    borrow: float = 0.0
    gross_entry: float = 0.0
    pending: int = 0


@dataclass
class BacktestResult:
    daily: pd.DataFrame
    trades: pd.DataFrame
    fills: pd.DataFrame
    signals: list
    config: dict
    rejected: dict = field(default_factory=dict)


class Backtester:
    def __init__(self, market: Market, programs: list[PairProgram], cfg: BacktestConfig | None = None):
        self.m = market
        self.programs = programs
        self.cfg = cfg or BacktestConfig()
        if self.cfg.execution not in ("next_open", "next_close", "same_close"):
            raise ValueError(self.cfg.execution)

    # -------------------------------------------------------------------------------------------------- helpers
    def _price(self, t: int, j: int, phase: Phase) -> tuple[float, bool]:
        """Execution price; falls back to the last valid close when the leg did not trade (stale = True)."""
        m = self.m
        if phase == Phase.OPEN and m.open is not None and np.isfinite(m.open[t, j]):
            return float(m.open[t, j]), False
        if np.isfinite(m.close[t, j]):
            return float(m.close[t, j]), phase == Phase.OPEN and m.open is not None
        k = m.last_valid[t, j]
        return (float(m.close[k, j]) if k >= 0 else np.nan), True

    def _mark(self, t: int, j: int) -> float:
        k = self.m.last_valid[t, j]
        return float(self.m.close[k, j]) if k >= 0 else np.nan

    def _cost_inputs(self, t: int, j: int):
        m = self.m
        g = lambda a: float(a[t, j]) if a is not None else np.nan  # noqa: E731
        return g(m.half_spread), g(m.vol), g(m.adv), g(m.raw_close)

    def roundtrip_rate(self, t: int, ia: int, ib: int, beta: float) -> float:
        """Round-trip cost per $ of gross for a pair at time t (used by the adaptive threshold)."""
        c = self.cfg.costs
        ra = c.one_way_rate(*self._cost_inputs(t, ia)[:3], dollars=1e5)
        rb = c.one_way_rate(*self._cost_inputs(t, ib)[:3], dollars=1e5)
        return 2.0 * (ra + abs(beta) * rb) / (1.0 + abs(beta))

    # ------------------------------------------------------------------------------------------------------ run
    def run(self) -> BacktestResult:
        m, cfg = self.m, self.cfg
        T = len(m.dates)
        progs = sorted(self.programs, key=lambda p: p.t0)
        if not progs:
            raise ValueError("no pair programs")
        t_start = min(p.t0 for p in progs)
        t_end = min(T, max(p.t1 for p in progs) + 2)
        by_start: dict[int, list] = {}
        for p in progs:
            by_start.setdefault(p.t0, []).append(p)
        active: dict[str, PairProgram] = {}
        states: dict[str, _PairState] = {}
        queue: list = []
        seq = itertools.count()
        cash = cfg.initial_equity
        rows, trades, fills, sig_log = [], [], [], []
        rejected: dict[str, int] = {}

        def reject(reason):
            rejected[reason] = rejected.get(reason, 0) + 1
        equity = cfg.initial_equity
        rule = cfg.rule

        def positions_value(t):
            val, gross, net_by_asset = 0.0, 0.0, {}
            for pid, st in states.items():
                for j, sh in st.shares.items():
                    if sh == 0:
                        continue
                    px = self._mark(t, j)
                    v = sh * px
                    val += v
                    gross += abs(v)
                    net_by_asset[j] = net_by_asset.get(j, 0.0) + v
            return val, gross, net_by_asset

        def schedule(t, sig_stamp, pid, j, shares, reason):
            if cfg.execution == "next_open":
                ex = Stamp(t + 1, Phase.OPEN)
            elif cfg.execution == "next_close":
                ex = Stamp(t + 1, Phase.CLOSE)
            else:
                ex = Stamp(t, Phase.CLOSE)
            o = OrderEvent(sig_stamp, ex, pid, j, float(shares), reason, next(seq))
            heapq.heappush(queue, (ex.day, int(ex.phase), o.seq, o))
            states[pid].pending += 1

        def process(t, phase):
            nonlocal cash
            while queue and (queue[0][0], queue[0][1]) <= (t, int(phase)):
                _, _, _, o = heapq.heappop(queue)
                st = states[o.pair_id]
                px, stale = self._price(o.exec_stamp.day if o.exec_stamp.day < T else T - 1, o.asset, o.exec_stamp.phase)
                ts = min(o.signal_stamp.day, T - 1)
                hs, vol, adv, raw = self._cost_inputs(ts, o.asset)
                if np.isfinite(raw) and np.isfinite(px) and np.isfinite(self.m.close[ts, o.asset]) and self.m.close[ts, o.asset] > 0:
                    raw = raw * px / self.m.close[ts, o.asset]   # raw price at the fill, for the share count
                dollars = o.shares * px if np.isfinite(px) else 0.0
                c = cfg.costs.one_way(dollars, hs, vol, adv, raw)
                tot = sum(c.values())
                cash -= dollars + tot
                st.cash -= dollars + tot
                for k, v in c.items():
                    st.costs[k] += v
                st.shares[o.asset] = st.shares.get(o.asset, 0.0) + o.shares
                if abs(st.shares[o.asset]) < 1e-9:
                    st.shares[o.asset] = 0.0
                fills.append({"day": o.exec_stamp.day, "phase": int(o.exec_stamp.phase), "pair_id": o.pair_id,
                              "asset": m.names[o.asset], "shares": o.shares, "price": px, "dollars": dollars,
                              "cost": tot, "stale": stale, "reason": o.reason, "signal_day": o.signal_stamp.day})
                st.pending -= 1
                if st.pending == 0:
                    if st.status == "pending_entry":
                        st.status = "open"
                        st.entry["fill_day"] = o.exec_stamp.day
                        st.entry["fill_phase"] = int(o.exec_stamp.phase)
                    elif st.status == "pending_rebalance":
                        st.status = "open"
                    elif st.status == "pending_exit":
                        close_trade(o.pair_id, t)

        def close_trade(pid, t):
            st = states[pid]
            pnl = st.cash   # all shares are flat now
            tr = {"pair_id": pid, **st.entry, "exit_fill_day": t, "pnl": pnl, "gross_entry": st.gross_entry,
                  "ret_on_gross": pnl / st.gross_entry if st.gross_entry else np.nan, "borrow": st.borrow,
                  **{f"cost_{k}": v for k, v in st.costs.items()}}
            tr["cost_total"] = sum(st.costs.values())
            trades.append(tr)
            prog = active.get(pid)
            states[pid] = _PairState()
            if prog is None:
                states.pop(pid, None)

        for t in range(t_start, t_end):
            for p in by_start.get(t, []):
                active[p.pair_id] = p
                states.setdefault(p.pair_id, _PairState())
            process(t, Phase.OPEN)
            process(t, Phase.CLOSE)
            # mark to market and borrow accrual
            borrow_day = 0.0
            for pid, st in states.items():
                for j, sh in st.shares.items():
                    if sh < 0:
                        fee = float(m.borrow_fee[j]) * cfg.costs.borrow_mult / 252.0 * abs(sh * self._mark(t, j))
                        st.borrow += fee
                        st.cash -= fee
                        cash -= fee
                        borrow_day += fee
            pv, gross, net_by_asset = positions_value(t)
            equity = cash + pv
            # decisions at the close of t
            n_open = sum(1 for s in states.values() if s.status != "flat")
            close_stamp = Stamp(t, Phase.CLOSE)
            for pid, p in list(active.items()):
                st = states[pid]
                i = t - p.t0
                last_day = t >= p.t1 - 1
                if i < 0:
                    continue
                if st.status == "open":
                    zt = p.z[i] if i < len(p.z) else np.nan
                    hold = t - st.entry.get("fill_day", t)
                    reason = None
                    # causal: a leg without a closing price today is treated as stopped (delisting, halt)
                    dead = not (np.isfinite(m.close[t, p.ia]) and np.isfinite(m.close[t, p.ib]))
                    if last_day:
                        reason = "window_end"
                    elif dead:
                        reason = "leg_stopped_trading"
                    elif np.isfinite(zt) and st.direction < 0 and zt <= st.entry["exit_level"]:
                        reason = "converged"
                    elif np.isfinite(zt) and st.direction > 0 and zt >= -st.entry["exit_level"]:
                        reason = "converged"
                    elif np.isfinite(zt) and st.direction < 0 and zt >= st.entry["stop_level"]:
                        reason = "stop_z"
                    elif np.isfinite(zt) and st.direction > 0 and zt <= -st.entry["stop_level"]:
                        reason = "stop_z"
                    elif hold >= rule.max_hold:
                        reason = "time_stop"
                    elif cfg.break_exit and p.alarm is not None and i < len(p.alarm) and p.alarm[i]:
                        reason = "break_alarm"
                    elif cfg.max_loss_frac is not None:
                        val = st.cash + sum(sh * self._mark(t, j) for j, sh in st.shares.items())
                        if val <= -cfg.max_loss_frac * st.gross_entry:
                            reason = "max_loss"
                    if reason:
                        st.status = "pending_exit"
                        st.entry["exit_signal_day"] = t
                        st.entry["exit_reason"] = reason
                        st.entry["z_exit"] = float(zt) if np.isfinite(zt) else np.nan
                        sig_log.append(SignalEvent(close_stamp, pid, "exit", float(zt), np.nan, reason))
                        for j, sh in list(st.shares.items()):
                            if sh != 0:
                                schedule(t, close_stamp, pid, j, -sh, reason)
                        if st.pending == 0:   # nothing to trade (should not happen)
                            close_trade(pid, t)
                    elif cfg.rebalance_hedge and i < len(p.beta) and np.isfinite(p.beta[i]):
                        b_now = float(p.beta[i])
                        b_hold = st.entry["beta"]
                        if abs(b_now - b_hold) > cfg.rebalance_band * max(abs(b_hold), 1e-6) and \
                                cfg.min_beta <= b_now <= cfg.max_beta:
                            pa, pb = self._mark(t, p.ia), self._mark(t, p.ib)
                            target_b = -np.sign(st.shares.get(p.ia, 0.0)) * b_now * abs(st.shares.get(p.ia, 0.0)) * pa / pb
                            d = target_b - st.shares.get(p.ib, 0.0)
                            if abs(d) * pb > 1e-6 * equity:
                                st.entry["beta"] = b_now
                                st.entry["n_rebalances"] = st.entry.get("n_rebalances", 0) + 1
                                st.status = "pending_rebalance"
                                schedule(t, close_stamp, pid, p.ib, d, "rebalance")
                elif st.status == "flat" and p.tradable and not last_day and t < p.t1 - 1:
                    if i >= len(p.z):
                        continue
                    if cfg.break_exit and p.alarm is not None and i < len(p.alarm) and p.alarm[i]:
                        reject("break_alarm_active")   # relationship flagged as broken: no new entries this window
                        continue
                    zt, bt = p.z[i], p.beta[i]
                    if not (np.isfinite(zt) and np.isfinite(bt)) or not (cfg.min_beta <= bt <= cfg.max_beta):
                        continue
                    rt = self.roundtrip_rate(t, p.ia, p.ib, bt) if rule.kind == "adaptive" else 0.0
                    vm = p.vol_mult[i] if p.vol_mult is not None else 1.0
                    e_lvl, x_lvl, s_lvl = rule.levels(vm, p.spread_sd[i], bt, rt)
                    if abs(zt) < e_lvl or abs(zt) >= s_lvl:
                        continue
                    direction = -1 if zt > 0 else 1
                    short_leg = p.ia if direction < 0 else p.ib
                    if not m.shortable[short_leg]:
                        reject("short_leg_not_borrowable")
                        continue
                    if n_open >= cfg.max_pairs:
                        reject("max_pairs")
                        continue
                    G = cfg.gross_per_pair * equity
                    if gross + G > cfg.max_gross_leverage * equity:
                        reject("max_gross_leverage")
                        continue
                    pa, pb = self._mark(t, p.ia), self._mark(t, p.ib)
                    if not (np.isfinite(pa) and np.isfinite(pb)) or pa <= 0 or pb <= 0:
                        continue
                    Da = G / (1.0 + abs(bt))
                    Db = bt * Da
                    sa = direction * Da / pa
                    sb = -direction * Db / pb
                    cap = cfg.max_name_weight * equity
                    if abs(net_by_asset.get(p.ia, 0.0) + sa * pa) > cap or abs(net_by_asset.get(p.ib, 0.0) + sb * pb) > cap:
                        reject("max_name_weight")
                        continue
                    st.status = "pending_entry"
                    st.direction = direction
                    st.gross_entry = G
                    st.entry = {"period": p.meta.get("period"), "signal_day": t, "z_entry": float(zt),
                                "beta": float(bt), "direction": direction, "entry_level": float(e_lvl),
                                "exit_level": float(x_lvl), "stop_level": float(s_lvl), "rt_cost_est": float(rt)}
                    sig_log.append(SignalEvent(close_stamp, pid, "enter_long" if direction > 0 else "enter_short",
                                               float(zt), float(bt)))
                    schedule(t, close_stamp, pid, p.ia, sa, "entry")
                    schedule(t, close_stamp, pid, p.ib, sb, "entry")
                    n_open += 1
                    gross += G
                    net_by_asset[p.ia] = net_by_asset.get(p.ia, 0.0) + sa * pa
                    net_by_asset[p.ib] = net_by_asset.get(p.ib, 0.0) + sb * pb
            if cfg.execution == "same_close":
                process(t, Phase.CLOSE)
                pv, gross, _ = positions_value(t)
                equity = cash + pv
            # retire programs whose window has ended and whose position is closed
            for pid, p in list(active.items()):
                if t >= p.t1 - 1 and states[pid].status == "flat":
                    active.pop(pid)
                    states.pop(pid, None)
            n_pos = sum(1 for s in states.values() if s.status != "flat")
            rows.append({"day": t, "equity": equity, "cash": cash, "gross": gross, "n_open": n_pos,
                         "borrow": borrow_day})
        # end of data: orders scheduled beyond the last day can never fill -> drop them, then liquidate whatever is
        # still held at the last close so that every position ends as a booked trade
        tl = t_end - 1
        queue.clear()
        for pid, st in list(states.items()):
            st.pending = 0
            if any(sh != 0 for sh in st.shares.values()):
                if st.status in ("pending_entry",) and not st.entry.get("fill_day"):
                    st.entry["fill_day"] = tl
                st.status = "pending_exit"
                st.entry.setdefault("exit_signal_day", tl)
                st.entry.setdefault("exit_reason", "end_of_data")
                for j, sh in list(st.shares.items()):
                    if sh != 0:
                        o = OrderEvent(Stamp(tl, Phase.CLOSE), Stamp(tl, Phase.CLOSE), pid, j, -sh, "end_of_data", next(seq))
                        heapq.heappush(queue, (tl, 1, o.seq, o))
                        st.pending += 1
            else:
                states[pid] = _PairState()
        process(tl, Phase.CLOSE)
        if rows:
            pv, gross, _ = positions_value(tl)
            rows[-1]["equity"] = cash + pv
            rows[-1]["cash"] = cash
            rows[-1]["gross"] = gross
        daily = pd.DataFrame(rows)
        daily["date"] = m.dates[daily["day"].to_numpy()]
        daily["ret"] = daily["equity"].pct_change().fillna(daily["equity"].iloc[0] / cfg.initial_equity - 1.0)
        tr = pd.DataFrame(trades)
        if len(tr):
            for c in ("signal_day", "fill_day", "exit_signal_day", "exit_fill_day"):
                if c in tr:
                    tr[c.replace("_day", "_date")] = [str(m.dates[int(v)])[:10] if pd.notna(v) else None for v in tr[c]]
            tr["holding_days"] = tr["exit_fill_day"] - tr["fill_day"]
        res = BacktestResult(daily, tr, pd.DataFrame(fills), sig_log, cfg.as_dict())
        res.rejected = rejected
        return res
