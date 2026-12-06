"""The pre-registered CRSP study (docs/PREREGISTRATION.md), in stages.

    signals   select pairs and compute every model's signals for every period (parallel, cached per period)
    validate  backtest dev + validation splits for every configuration; freeze the best per family
    test      run the frozen configurations on the test split; primary tests H1-H3 with Holm; every look is
              logged in the holdout ledger and another look needs confirm=True (used for Amendments 2 and 3)
    explore   secondary analyses S1-S7 (labelled exploratory)
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..backtest import Backtester, BacktestConfig, CostModel, Market, PairProgram, ZERO_COSTS, summarize
from ..data.crsp import load_study_panel
from ..data.provenance import utc_now
from ..signals.thresholds import ThresholdRule
from ..stats.inference import diebold_mariano, holm, sharpe, sharpe_diff_test
from ..version import MODEL_VERSIONS, __version__
from .walkforward import FAMILIES, SPECS, _init_worker, _run_one, make_periods

ROOT = pathlib.Path(__file__).resolve().parents[3]
RULES = {"fixed": ThresholdRule("fixed", 2.0, 0.5, 4.0, 60), "vol": ThresholdRule("vol", 2.0, 0.5, 4.0, 60),
         "adaptive": ThresholdRule("adaptive", 2.0, 0.5, 4.0, 60, cost_mult=2.0)}
RULE_ORDER = ["fixed", "vol", "adaptive"]


def prereg_hash() -> str:
    return hashlib.sha256((ROOT / "docs" / "PREREGISTRATION.md").read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ signals
def stage_signals(panel_path, out_dir, workers: int = 4, specs=SPECS) -> list[str]:
    P = load_study_panel(panel_path)
    periods = make_periods(P.dates)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "periods.json").write_text(json.dumps([p.__dict__ for p in periods], indent=1), encoding="utf-8")
    jobs = [(p, specs, str(out)) for p in periods]
    t0 = time.time()
    done = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(panel_path),)) as ex:
        for i, fn in enumerate(ex.map(_run_one, jobs)):
            done.append(fn)
            print(f"[{i + 1}/{len(jobs)}] {pathlib.Path(fn).name}  {time.time() - t0:.0f}s", flush=True)
    return done


def load_periods(out_dir, splits=None) -> list[dict]:
    res = []
    for fn in sorted(pathlib.Path(out_dir).glob("period_*.pkl")):
        with open(fn, "rb") as f:
            r = pickle.load(f)
        if splits is None or r["period"]["split"] in splits:
            res.append(r)
    return res


# ------------------------------------------------------------------------------------------------ backtests
def build_market(P, borrow_fee: float = 0.0025) -> Market:
    return Market(P.dates, P.names, P.close, open=P.open, raw_close=P.raw_close, half_spread=P.half_spread,
                  vol=P.vol, adv=P.adv, borrow_fee=np.full(len(P.permnos), borrow_fee),
                  shortable=np.ones(len(P.permnos), bool))


def programs(results: list[dict], spec: str) -> list[PairProgram]:
    out = []
    for r in results:
        for d in r["programs"].get(spec, []):
            out.append(PairProgram(d["pair_id"], d["ia"], d["ib"], d["t0"], d["t1"], d["z"].astype(float),
                                   d["beta"].astype(float), d["spread_sd"].astype(float),
                                   d["vol_mult"].astype(float), d["alarm"], d["tradable"],
                                   {"period": r["period"]["k"], "info": d["info"]}))
    return out


def run_config(market: Market, results, spec: str, rule: str, *, costs: CostModel | None = None,
               execution: str = "next_open", break_exit: bool = False, keep_trades: bool = False) -> dict:
    progs = programs(results, spec)
    if not progs:
        return {"summary": {"n_trades": 0, "sharpe": np.nan}, "daily": None}
    cfg = BacktestConfig(rule=RULES[rule], costs=costs if costs is not None else CostModel(), execution=execution,
                         break_exit=break_exit)
    res = Backtester(market, progs, cfg).run()
    s = summarize(res.daily, res.trades, res.fills, cfg.initial_equity)
    s["rejected"] = res.rejected
    out = {"summary": s, "daily": res.daily[["date", "ret", "equity", "gross", "n_open"]].copy()}
    if keep_trades:
        out["trades"] = res.trades
    return out


def _flat(d: dict, prefix: str = "") -> dict:
    return {f"{prefix}{k}": v for k, v in d.items() if not isinstance(v, (dict, list))}


# ------------------------------------------------------------------------------------------------ validate
def stage_validate(panel_path, sig_dir, out_dir) -> dict:
    P = load_study_panel(panel_path)
    mk = build_market(P)
    out = pathlib.Path(out_dir)
    (out / "daily").mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("dev", "val"):
        res = load_periods(sig_dir, {split})
        for spec in SPECS:
            for rule in RULE_ORDER:
                t0 = time.time()
                r = run_config(mk, res, spec, rule)
                s = r["summary"]
                rows.append({"split": split, "spec": spec, "rule": rule, **_flat(s)})
                if r["daily"] is not None:
                    r["daily"].to_parquet(out / "daily" / f"{split}__{spec}__{rule}.parquet")
                print(f"{split} {spec:13s} {rule:8s} SR {s.get('sharpe', np.nan):6.2f} trades {s.get('n_trades', 0):5d} "
                      f"({time.time() - t0:.1f}s)", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "validation_table.csv", index=False)
    frozen = {"created_at": utc_now(), "prereg_sha256": prereg_hash(), "package_version": __version__,
              "model_versions": MODEL_VERSIONS, "selection_metric": "net Sharpe on the validation split",
              "families": {}}
    val = tab[tab["split"] == "val"].copy()
    for fam, cands in FAMILIES.items():
        sub = val[val["spec"].isin(cands)].copy()
        sub["rule_rank"] = sub["rule"].map({r: i for i, r in enumerate(RULE_ORDER)})
        sub["cand_rank"] = sub["spec"].map({c: i for i, c in enumerate(cands)})
        sub = sub.sort_values(["sharpe", "rule_rank", "cand_rank"], ascending=[False, True, True])
        sub = sub[np.isfinite(sub["sharpe"])]
        best = sub.iloc[0]
        frozen["families"][fam] = {"spec": best["spec"], "rule": best["rule"], "val_sharpe": float(best["sharpe"]),
                                   "val_n_trades": int(best["n_trades"])}
    (ROOT / "configs").mkdir(exist_ok=True)
    (ROOT / "configs" / "frozen_test_config.json").write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    return frozen


# ------------------------------------------------------------------------------------------------ test
def stage_test(panel_path, sig_dir, out_dir, *, confirm: bool = False) -> dict:
    cfg_path = ROOT / "configs" / "frozen_test_config.json"
    if not cfg_path.exists():
        raise SystemExit("run the validation stage first: no frozen configuration")
    frozen = json.loads(cfg_path.read_text(encoding="utf-8"))
    if frozen["prereg_sha256"] != prereg_hash():
        raise SystemExit("docs/PREREGISTRATION.md changed after the configuration was frozen")
    out = pathlib.Path(out_dir)
    ledger_fn = out / "holdout_ledger.json"
    ledger = json.loads(ledger_fn.read_text(encoding="utf-8")) if ledger_fn.exists() else []
    if ledger and not confirm:
        raise SystemExit(f"the test split was already evaluated {len(ledger)} time(s); pass confirm=True to look again")
    P = load_study_panel(panel_path)
    mk = build_market(P)
    res = load_periods(sig_dir, {"test"})
    (out / "daily").mkdir(parents=True, exist_ok=True)
    runs = {}
    for fam, c in frozen["families"].items():
        r = run_config(mk, res, c["spec"], c["rule"], keep_trades=True)
        runs[fam] = r
        r["daily"].to_parquet(out / "daily" / f"test__{c['spec']}__{c['rule']}.parquet")
        r["trades"].to_csv(out / f"test_trades__{fam}.csv", index=False)
    rets = {fam: r["daily"]["ret"].to_numpy() for fam, r in runs.items()}
    comps = [("H1", "kalman_hedge", "rolling"), ("H2", "kalman_hedge", "static"), ("H3", "kalman_spread", "rolling")]
    tests = []
    for h, a, b in comps:
        d = sharpe_diff_test(rets[a], rets[b], B=2000, mean_block=10.0, seed=7)
        tests.append({"hypothesis": h, "a": a, "b": b, "spec_a": frozen["families"][a]["spec"],
                      "spec_b": frozen["families"][b]["spec"], "sharpe_a": sharpe(rets[a]), "sharpe_b": sharpe(rets[b]),
                      **d})
    adj = holm([t["pvalue"] for t in tests])
    for t, p in zip(tests, adj):
        t["p_holm"] = float(p)
        t["supported"] = bool(t["diff"] > 0 and p < 0.05)
    summary = {fam: r["summary"] for fam, r in runs.items()}
    result = {"run_at": utc_now(), "prereg_sha256": frozen["prereg_sha256"], "frozen": frozen, "tests": tests,
              "summary": summary}
    (out / "test_results.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    ledger.append({"run_at": result["run_at"], "prereg_sha256": frozen["prereg_sha256"],
                   "configs": {f: f"{c['spec']}|{c['rule']}" for f, c in frozen["families"].items()}})
    ledger_fn.write_text(json.dumps(ledger, indent=1), encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------------ explore
def stage_explore(panel_path, sig_dir, out_dir) -> dict:
    frozen = json.loads((ROOT / "configs" / "frozen_test_config.json").read_text(encoding="utf-8"))
    P = load_study_panel(panel_path)
    mk = build_market(P)
    out = pathlib.Path(out_dir)
    res = load_periods(sig_dir, {"test"})
    rows = []
    fam_rule = {f: c["rule"] for f, c in frozen["families"].items()}
    kh = frozen["families"]["kalman_hedge"]
    # S2: process-noise sensitivity (every Kalman-hedge candidate with the frozen Kalman rule), plus S1 gross
    for spec in SPECS:
        for label, costs in (("net", None), ("gross", ZERO_COSTS)):
            r = run_config(mk, res, spec, kh["rule"], costs=costs)
            rows.append({"analysis": "S1/S2 all specs, Kalman rule", "spec": spec, "rule": kh["rule"], "costs": label,
                         **_flat(r["summary"])})
            if r["daily"] is not None:
                r["daily"].to_parquet(out / "daily" / f"testx__{spec}__{kh['rule']}__{label}.parquet")
    # S1: break-even cost multiplier per frozen family
    for fam, c in frozen["families"].items():
        for k in (0.0, 0.5, 1.0, 2.0, 3.0):
            r = run_config(mk, res, c["spec"], c["rule"], costs=CostModel().scaled(k) if k > 0 else ZERO_COSTS)
            rows.append({"analysis": "S1 cost multiplier", "family": fam, "spec": c["spec"], "rule": c["rule"],
                         "cost_mult": k, **_flat(r["summary"])})
    # S3: break-alarm exit on the frozen Kalman hedge (and on every frozen family for context)
    for fam, c in frozen["families"].items():
        r = run_config(mk, res, c["spec"], c["rule"], break_exit=True)
        rows.append({"analysis": "S3 break exit", "family": fam, "spec": c["spec"], "rule": c["rule"],
                     **_flat(r["summary"])})
    # S6: same-close fills (look-ahead illusion) vs next open
    for fam, c in frozen["families"].items():
        for ex in ("same_close", "next_close"):
            r = run_config(mk, res, c["spec"], c["rule"], execution=ex)
            rows.append({"analysis": "S6 execution", "family": fam, "spec": c["spec"], "rule": c["rule"],
                         "execution": ex, **_flat(r["summary"])})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "explore_table.csv", index=False)
    # S4 / S5 / S7 from the per-pair diagnostics
    diag = pd.DataFrame([d for r in res for d in r["diag"] if "error" not in d])
    diag.to_csv(out / "test_pair_diagnostics.csv", index=False)
    pairs = pd.DataFrame([{**p, "period": r["period"]["k"]} for r in res for p in r["pairs"]])
    pairs.to_csv(out / "test_pairs.csv", index=False)
    return {"rows": len(tab), "diag_rows": len(diag), "fam_rule": fam_rule}


def hedge_quality_tests(diag: pd.DataFrame, a: str, b: str) -> dict:
    """S4: share of pair-windows where model a has the lower one-step hedged-return variance than model b."""
    pa = diag[diag["spec"] == a].set_index("pair_id")["hedged_var"]
    pb = diag[diag["spec"] == b].set_index("pair_id")["hedged_var"]
    j = pd.concat([pa, pb], axis=1, keys=["a", "b"]).dropna()
    ratio = (j["a"] / j["b"])
    return {"n": int(len(j)), "share_a_better": float(np.mean(j["a"] < j["b"])),
            "median_var_ratio": float(ratio.median()), "mean_log_ratio": float(np.log(ratio).mean()),
            "t_log_ratio": float(np.log(ratio).mean() / (np.log(ratio).std(ddof=1) / np.sqrt(len(j))))}


__all__ = ["stage_signals", "stage_validate", "stage_test", "stage_explore", "load_periods", "build_market",
           "programs", "run_config", "hedge_quality_tests", "diebold_mariano"]
