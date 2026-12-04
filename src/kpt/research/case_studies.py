"""Case studies on the named pairs (Yahoo daily bars to November 2026).

These pairs are hand-picked survivors, so their results are illustrations, not evidence. To avoid tuning on them,
the walk-forward backtests use the configurations frozen on the CRSP validation split
(configs/frozen_test_config.json) with the same formation / trading windows and execution rules.

The module also produces the data behind the web terminal:
* weekly history of hedge ratios, spreads and z-scores for the frozen models;
* a daily grid of the Kalman hedge over the last three years for process-noise x measurement-noise settings
  (what the terminal's sliders select from: only derived analytics, never the raw prices);
* the "is this residual tradable?" analytics at the latest date;
* break diagnostics: CUSUM path, Page CUSUM alarms, PELT change points, rolling Engle-Granger p-values.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from ..backtest import Backtester, BacktestConfig, CostModel, Market, PairProgram, ZERO_COSTS, summarize
from ..data import universe, yahoo
from ..signals.hedges import build_model
from ..signals.opportunity import assess
from ..signals.thresholds import ThresholdRule
from ..ssm.fast import dynreg_filter, first_finite
from ..stats.breaks import cusum, page_cusum, pelt, rolling_engle_granger
from ..stats.diagnostics import innovation_report
from ..stats.ols import simple_ols
from ..stats.ou import fit_ou
from ..stats.unitroot import engle_granger
from .walkforward import PAGE_H, PAGE_K

ROOT = pathlib.Path(__file__).resolve().parents[3]
ETFS = {"QQQ", "SMH", "SOXX", "XLK", "XLI", "EWA", "EWC", "GLD", "IAU", "SPY", "IVV"}
DEFAULT_FROZEN = {"static": {"spec": "STATIC", "rule": "fixed"}, "engle_granger": {"spec": "EG", "rule": "fixed"},
                  "rolling": {"spec": "ROLL120", "rule": "fixed"}, "kalman_hedge": {"spec": "KF-MLE", "rule": "fixed"},
                  "kalman_spread": {"spec": "KF-SPREAD", "rule": "fixed"}}
RULES = {"fixed": ThresholdRule("fixed", 2.0, 0.5, 4.0, 60), "vol": ThresholdRule("vol", 2.0, 0.5, 4.0, 60),
         "adaptive": ThresholdRule("adaptive", 2.0, 0.5, 4.0, 60, cost_mult=2.0)}
DELTA_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
R_MULT = [0.25, 1.0, 4.0]


def frozen_configs() -> dict:
    fn = ROOT / "configs" / "frozen_test_config.json"
    if fn.exists():
        return {k: {"spec": v["spec"], "rule": v["rule"]} for k, v in json.loads(fn.read_text())["families"].items()}
    return DEFAULT_FROZEN


def load_wide(raw_dir=None):
    raw = pathlib.Path(raw_dir) if raw_dir else ROOT / "data" / "raw" / "yahoo"
    panel = yahoo.load_panel(raw)
    return {f: yahoo.wide(panel, f) for f in ("adjclose", "adjopen", "close", "rawclose", "volume")}


def pair_market(W: dict, tickers: list[str]) -> tuple[Market, pd.DatetimeIndex]:
    px = W["adjclose"][tickers].dropna()
    idx = px.index
    close = px.to_numpy(float)
    opn = W["adjopen"][tickers].reindex(idx).to_numpy(float)
    raw = W["rawclose"][tickers].reindex(idx).to_numpy(float)      # traded price (splits undone): per-share commission
    split_adj = W["close"][tickers].reindex(idx).to_numpy(float)   # Yahoo's close and volume are both split-adjusted,
    volu = W["volume"][tickers].reindex(idx).to_numpy(float)       # so their product is the dollar volume
    hs = np.column_stack([np.full(len(idx), 0.5e-4 if t in ETFS else 1.5e-4) for t in tickers])
    mk = Market(idx.to_numpy().astype("datetime64[D]"), tickers, close, open=opn, raw_close=raw, half_spread=hs,
                vol=Market.trailing_vol(close), adv=Market.trailing_adv(split_adj, volu),
                borrow_fee=np.full(len(tickers), 0.0025), shortable=np.ones(len(tickers), bool))
    return mk, idx


def walk_forward_pair(W, ytk: str, xtk: str, *, form_len: int = 504, trade_len: int = 126, frozen=None) -> dict:
    frozen = frozen or frozen_configs()
    mk, idx = pair_market(W, [ytk, xtk])
    ly, lx = np.log(mk.close[:, 0]), np.log(mk.close[:, 1])
    n = len(idx)
    out = {"pair": f"{ytk}/{xtk}", "start": str(idx[0].date()), "end": str(idx[-1].date()), "families": {}}
    progs = {f: [] for f in frozen}
    infos = {f: [] for f in frozen}
    t = form_len
    k = 0
    while t < n - 5:
        te = min(n, t + trade_len)
        fs = t - form_len
        for fam, c in frozen.items():
            sig = build_model(c["spec"]).compute(ly[fs:te], lx[fs:te], form_len)
            sl = slice(form_len, None)
            trad = bool(sig.info.get("tradable", True)) if c["spec"] == "EG" else True
            progs[fam].append(PairProgram(f"{ytk}/{xtk}#{k}", 0, 1, t, te, sig.z[sl], sig.beta[sl], sig.spread_sd[sl],
                                          sig.vol_mult[sl], None, trad, {"period": k}))
            infos[fam].append({"period": k, "start": str(idx[t].date()),
                               **{kk: v for kk, v in sig.info.items() if isinstance(v, (int, float, bool, str))}})
        t += trade_len
        k += 1
    for fam, c in frozen.items():
        res = {}
        for lab, costs in (("net", CostModel()), ("gross", ZERO_COSTS)):
            r = Backtester(mk, progs[fam], BacktestConfig(gross_per_pair=1.0, max_name_weight=1.0,
                                                          max_gross_leverage=2.0, rule=RULES[c["rule"]],
                                                          costs=costs)).run()
            s = summarize(r.daily, r.trades, r.fills, 1e7)
            res[lab] = {k2: v for k2, v in s.items() if not isinstance(v, dict)}
            if lab == "net":
                eq = r.daily[["date", "equity"]].copy()
                eq["date"] = pd.to_datetime(eq["date"])
                wk = eq.set_index("date")["equity"].resample("W-FRI").last().dropna()
                res["equity_weekly"] = {"dates": [str(d.date()) for d in wk.index], "equity": (wk / 1e7).round(5).tolist()}
                res["trades"] = r.trades[["signal_date", "fill_date", "exit_signal_date", "exit_fill_date", "direction",
                                          "z_entry", "z_exit", "exit_reason", "ret_on_gross", "holding_days"]].to_dict("records") \
                    if len(r.trades) else []
        out["families"][fam] = {"spec": c["spec"], "rule": c["rule"], **res, "periods": infos[fam]}
    return out


def kalman_grid(ly, lx, dates, *, n_form: int = 504, days: int = 756, deltas=DELTA_GRID, rmult=R_MULT) -> dict:
    """Kalman hedge for every (delta, measurement-noise multiplier): daily paths over the last ``days`` days.

    Estimation window = the n_form days BEFORE the display window (h_hat from OLS there); the filter starts at the
    beginning of that window so the displayed part is genuinely out of sample for h_hat.
    """
    n = len(ly)
    s0 = max(0, n - days - n_form)
    yy, xx = ly[s0:], lx[s0:]
    _, _, sd, _ = simple_ols(yy[:n_form], xx[:n_form])
    h0 = sd * sd
    c = first_finite(xx)
    disp = slice(n_form, None)
    out = {"dates": [str(d)[:10] for d in dates[s0:][disp]], "h_hat": h0, "deltas": deltas, "rmult": rmult, "grid": {}}
    for d in deltas:
        for rm in rmult:
            h = h0 * rm
            f = dynreg_filter(yy, xx - c, d * h0, d * h0, h, a0=yy[0], b0=1.0, burn=2)
            z = f.v / np.sqrt(f.F)
            pos = _positions(z[disp], 2.0, 0.5, 4.0)
            key = f"{d:g}|{rm:g}"
            # compact: positions and the innovation itself (= z * band / 2) are recomputed in the browser
            out["grid"][key] = {"beta": np.round(f.beta_filt[disp], 3).tolist(),
                                "beta_sd": np.round(np.sqrt(f.P_filt[disp, 2]), 4).tolist(),
                                "z": np.round(z[disp], 2).tolist(),
                                "band": np.round(2 * np.sqrt(f.F[disp]), 4).tolist(),
                                "n_trades": int(np.sum(np.diff(np.r_[0, pos]) != 0) // 2),
                                "loglik": round(float(np.sum(f.loglik_t[disp])), 2)}
    return out


def _positions(z, entry, exit_, stop):
    """Simple position path (+1 long spread, -1 short, 0 flat) from a z series (illustration for the sliders)."""
    pos = np.zeros(len(z), dtype=int)
    cur = 0
    for i, v in enumerate(z):
        if not np.isfinite(v):
            pos[i] = cur
            continue
        if cur == 0:
            if entry <= v < stop:
                cur = -1
            elif -stop < v <= -entry:
                cur = 1
        elif cur == -1 and (v <= exit_ or v >= stop):
            cur = 0
        elif cur == 1 and (v >= -exit_ or v <= -stop):
            cur = 0
        pos[i] = cur
    return pos


def break_diagnostics(ly, lx, dates, *, n_form: int = 504, days: int = 252) -> dict:
    """Monitor the last ``days`` days against the relationship fitted on the ``n_form`` days before them - the same
    formation -> monitoring layout as the CRSP study (an old formation window would alarm on ordinary drift)."""
    n = len(ly)
    s0 = max(0, n - days - n_form)
    y, x = ly[s0:], lx[s0:]
    a, b, _, _ = simple_ols(y[:n_form], x[:n_form])
    s = y - a - b * x
    f = fit_ou(s[:n_form])
    u = np.full(len(s), np.nan)
    u[1:] = (s[1:] - f.c - f.phi * s[:-1]) / f.sigma_u
    pc = page_cusum(u[n_form:], PAGE_K, PAGE_H, reset=True)
    cs = cusum(y[n_form:], x[n_form:])
    cps = pelt(s[n_form:], min_size=20)
    re = rolling_engle_granger(y, x, 252, 21)
    d = [str(v)[:10] for v in dates[s0:][n_form:]]
    return {"dates": d, "frozen_spread": np.round(s[n_form:], 5).tolist(),
            "page_pos": np.round(pc.s_pos, 3).tolist(), "page_neg": np.round(pc.s_neg, 3).tolist(),
            "page_h": PAGE_H, "page_alarms": [d[i] for i in pc.alarms],
            "cusum": np.round(np.nan_to_num(cs.path, nan=0.0), 3).tolist(),
            "cusum_upper": np.round(np.nan_to_num(cs.upper, nan=0.0), 3).tolist(),
            "cusum_reject": cs.reject, "cusum_first": d[cs.first_cross] if cs.first_cross is not None else None,
            "pelt": [d[i] for i in cps], "rolling_eg_p": np.round(np.nan_to_num(re["pvalue"][n_form:], nan=1.0), 3).tolist(),
            "formation_beta": b, "formation_alpha": a, "ou_half_life": f.half_life}


def history_weekly(ly, lx, dates, frozen, n_form: int = 504) -> dict:
    """Full-history paths of each frozen model's hedge ratio and z-score, fitted once on the first n_form days."""
    out = {}
    idx = pd.DatetimeIndex(dates)
    wk = pd.Series(np.arange(len(idx)), index=idx).resample("W-FRI").last().dropna().astype(int).to_numpy()
    wk = wk[wk >= n_form]
    out["dates"] = [str(idx[i].date()) for i in wk]
    for fam, c in frozen.items():
        if fam == "engle_granger":
            continue
        sig = build_model(c["spec"]).compute(ly, lx, n_form)
        out[fam] = {"spec": c["spec"], "beta": np.round(sig.beta[wk], 4).tolist(), "z": np.round(sig.z[wk], 3).tolist()}
    return out


def opportunity_now(ly, lx, mk: Market, frozen, n_form: int = 504, breaks: dict | None = None) -> dict:
    n = len(ly)
    days_since = None
    coint_p = None
    if breaks:
        if breaks["page_alarms"]:
            last = np.datetime64(breaks["page_alarms"][-1])
            days_since = int(np.sum(mk.dates > last))
        coint_p = breaks["rolling_eg_p"][-1] if breaks["rolling_eg_p"] else None
    s0 = max(0, n - 2 * n_form)
    y, x = ly[s0:], lx[s0:]
    out = {}
    for fam, c in frozen.items():
        if fam == "engle_granger":
            continue
        sig = build_model(c["spec"]).compute(y, x, n_form)
        t = len(y) - 1
        hs = mk.half_spread[-1]
        cm = CostModel()
        ow = (cm.one_way_rate(hs[0], mk.vol[-1, 0], mk.adv[-1, 0]), cm.one_way_rate(hs[1], mk.vol[-1, 1], mk.adv[-1, 1]))
        o = assess(y, x, t, beta=float(sig.beta[t]), beta_sd=float(sig.beta_sd[t]), z_signal=float(sig.z[t]),
                   spread=float(sig.spread[t]), spread_sd=float(sig.spread_sd[t]), innovation=float(sig.innov[t]),
                   innovation_sd=float(sig.innov_sd[t]), one_way_cost=ow, names=tuple(mk.names),
                   days_since_break_alarm=days_since, coint_pvalue=coint_p)
        rep = innovation_report(sig.innov[n_form:] / sig.innov_sd[n_form:])
        out[fam] = {"spec": c["spec"], **o.as_dict(),
                    "diagnostics": {k: rep[k] for k in ("n", "mean", "variance")} |
                    {"ljung_box_p": rep["ljung_box"]["pvalue"], "jarque_bera_p": rep["jarque_bera"]["pvalue"],
                     "arch_p": rep["arch_lm"]["pvalue"], "pit_ks_p": rep["pit_ks"]["pvalue"], "acf": rep["acf"][:11]}}
    return out


def run_case(W, pr: dict, frozen) -> dict:
    ytk, xtk = pr["y"], pr["x"]
    mk, idx = pair_market(W, [ytk, xtk])
    ly, lx = np.log(mk.close[:, 0]), np.log(mk.close[:, 1])
    dates = mk.dates
    eg = engle_granger(ly[-504:], lx[-504:])
    res = {"id": pr["id"], "group": pr["group"], "y": ytk, "x": xtk, "note": pr.get("note", ""),
           "start": str(dates[0]), "end": str(dates[-1]), "n_days": int(len(dates)),
           "eg_last2y": {"stat": eg.stat, "pvalue": eg.pvalue, "beta": float(eg.beta[0])}}
    res["walk_forward"] = walk_forward_pair(W, ytk, xtk, frozen=frozen)
    res["history"] = history_weekly(ly, lx, dates, frozen)
    res["kalman_grid"] = kalman_grid(ly, lx, dates)
    res["breaks"] = break_diagnostics(ly, lx, dates, days=252)
    res["opportunity"] = opportunity_now(ly, lx, mk, frozen, breaks=res["breaks"])
    return res


def run_all(out_dir=None, pairs=None) -> list[str]:
    out = pathlib.Path(out_dir) if out_dir else ROOT / "results" / "cases"
    out.mkdir(parents=True, exist_ok=True)
    W = load_wide()
    frozen = frozen_configs()
    done = []
    for pr in pairs or universe.load_pairs():
        if pr.get("basket"):
            continue
        r = run_case(W, pr, frozen)
        fn = out / f"{pr['y']}_{pr['x']}.json"
        fn.write_text(json.dumps(clean(r), allow_nan=False), encoding="utf-8")
        done.append(str(fn))
        wf = r["walk_forward"]["families"]
        print(pr["id"], {f: round(v["net"]["sharpe"], 2) if v["net"]["n_trades"] else None for f, v in wf.items()},
              flush=True)
    return done


def clean(o):
    """Recursively turn numpy scalars/arrays into JSON types and NaN/inf into null (browsers reject NaN)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if o is None or isinstance(o, str):
        return o
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(o)[:10]
    return str(o)


def update_family(fam: str, out_dir=None) -> list[str]:
    """Recompute one family's walk-forward, weekly history and opportunity in existing case files (after its frozen
    configuration changed), leaving the other families, the noise grid and the break diagnostics as they are."""
    out = pathlib.Path(out_dir) if out_dir else ROOT / "results" / "cases"
    W = load_wide()
    c = {fam: frozen_configs()[fam]}
    done = []
    for fn in sorted(out.glob("*.json")):
        r = json.loads(fn.read_text(encoding="utf-8"))
        if r.get("kind") == "basket":
            continue
        mk, _ = pair_market(W, [r["y"], r["x"]])
        ly, lx = np.log(mk.close[:, 0]), np.log(mk.close[:, 1])
        r["walk_forward"]["families"][fam] = walk_forward_pair(W, r["y"], r["x"], frozen=c)["families"][fam]
        r["history"][fam] = history_weekly(ly, lx, mk.dates, c)[fam]
        r["opportunity"][fam] = opportunity_now(ly, lx, mk, c, breaks=r["breaks"])[fam]
        fn.write_text(json.dumps(clean(r), allow_nan=False), encoding="utf-8")
        done.append(r["id"])
        v = r["walk_forward"]["families"][fam]["net"]
        print(r["id"], fam, c[fam]["spec"], "net SR", round(v["sharpe"], 2) if v.get("n_trades") else None, flush=True)
    return done


def update_walk_forward(out_dir=None) -> list[str]:
    """Recompute every family's walk-forward backtest in existing case files (after a fix to a cost input), leaving
    the histories, noise grid, break diagnostics and opportunity analytics, none of which depend on it, as they are."""
    out = pathlib.Path(out_dir) if out_dir else ROOT / "results" / "cases"
    W = load_wide()
    frozen = frozen_configs()
    done = []
    for fn in sorted(out.glob("*.json")):
        r = json.loads(fn.read_text(encoding="utf-8"))
        if r.get("kind") == "basket":
            continue
        r["walk_forward"] = walk_forward_pair(W, r["y"], r["x"], frozen=frozen)
        fn.write_text(json.dumps(clean(r), allow_nan=False), encoding="utf-8")
        done.append(r["id"])
        wf = r["walk_forward"]["families"]
        print(r["id"], {f: round(v["net"]["sharpe"], 2) if v["net"]["n_trades"] else None for f, v in wf.items()},
              flush=True)
    return done


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return str(o)
