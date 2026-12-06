"""Export every result in the standard schema (docs/SCHEMAS.md) to exports/ - derived analytics only.

    python scripts/export_results.py

Writes:
    exports/kpt-<id>.json (+ _daily.csv, _returns.csv, _qros-run.json)   one envelope per experiment
    exports/index.json, exports/index.csv                                the catalogue the platform reads first
    exports/tables/*.csv                                                 study tables (validation, exploratory,
                                                                         hedge quality, synthetic, case studies)
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kpt.data.provenance import Manifest, sha256_file  # noqa: E402
from kpt.export import write_experiment, write_index  # noqa: E402
from kpt.research.crsp_study import hedge_quality_tests  # noqa: E402

OUT = ROOT / "exports"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
CRSP = ROOT / "results" / "crsp"
# the test split's third look (holdout ledger): Amendment 2 (raw prices, daily delisting returns) and Amendment 3
# (traded dollar volume, reports/REPORT.md section 11); the first and second looks are exported as superseded diagnostics
TEST_EVIDENCE = "out-of-sample test (pre-registered; corrected run, third look: Amendments 2 and 3)"
# SHA-256 of the study panels the superseded looks used, as recorded in their exports (exports/archive_first_look/ and
# the 3 December 2026 exports): adjusted prices (first look), ADV from adjusted close x adjusted volume (second look)
FIRST_LOOK_DIGEST = "3d439f066b7b3925507f7ea6395d1e7e30840d4a8c61b5d48db2d2dcf9f8a04e"
SECOND_LOOK_DIGEST = "90647a6680e9e0d96d33e3a9459d5f9baa883ca4d917e2588961c89976f29d1f"


def crsp_data():
    fn = ROOT / "data" / "processed" / "crsp_study.npz"
    return {"dataset": "crsp_study", "source": "CRSP daily stock file via WRDS (dsf, dsenames, dsedelist, dsp500list)",
            "licence": "CRSP/WRDS licence: raw data not redistributed; only derived, aggregated results are exported",
            "licensed": True, "dataset_digest": sha256_file(fn) if fn.exists() else None,
            "universe": "point-in-time S&P 500 members, FF48 industries 21, 22, 24, 34, 35, 36, 37, 40"}


def main():
    frozen = json.loads((ROOT / "configs" / "frozen_test_config.json").read_text())
    test = json.loads((CRSP / "test_results.json").read_text())
    data = crsp_data()
    # ---- primary test: one experiment per frozen family
    for fam, c in frozen["families"].items():
        daily = pd.read_parquet(CRSP / "daily" / f"test__{c['spec']}__{c['rule']}.parquet")
        write_experiment(OUT, name=f"CRSP test {fam}: {c['spec']} ({c['rule']} rule)", kind="backtest",
                         evidence=TEST_EVIDENCE,
                         config={"family": fam, "spec": c["spec"], "rule": c["rule"], "split": "test",
                                 "execution": "next_open", "prereg_sha256": frozen["prereg_sha256"]},
                         metrics={k: v for k, v in test["summary"][fam].items() if not isinstance(v, dict)},
                         data={**data, "period": ["2013-01-01", "2024-12-31"]}, daily=daily, strategy=c["spec"],
                         period=("2013-01-01", "2024-12-31"))
    # ---- hypothesis tests as one diagnostic experiment
    write_experiment(OUT, name="CRSP pre-registered hypotheses H1-H3", kind="diagnostic",
                     evidence=TEST_EVIDENCE,
                     config={"prereg_sha256": frozen["prereg_sha256"], "test": "stationary bootstrap, Holm"},
                     metrics={f"{t['hypothesis']}_diff": t["diff"] for t in test["tests"]} |
                     {f"{t['hypothesis']}_p_holm": t["p_holm"] for t in test["tests"]},
                     data={**data, "period": ["2013-01-01", "2024-12-31"]}, extra={"tests": test["tests"]}, qros=False)
    # ---- first look (adjusted-price bug) vs the corrected run
    old = json.loads((CRSP / "archive_v2_adjusted_prices" / "test_results.json").read_text())
    rows = []
    for fam, c in frozen["families"].items():
        oc = old["frozen"]["families"][fam]
        rows.append({"family": fam, "first_look_config": f"{oc['spec']}|{oc['rule']}", "first_look_sharpe": old["summary"][fam]["sharpe"],
                     "first_look_costs_bps_yr": old["summary"][fam]["cost_total_bps_yr"],
                     "corrected_config": f"{c['spec']}|{c['rule']}", "corrected_sharpe": test["summary"][fam]["sharpe"],
                     "corrected_costs_bps_yr": test["summary"][fam]["cost_total_bps_yr"]})
    pd.DataFrame(rows).to_csv(TAB / "crsp_test_first_vs_corrected_families.csv", index=False)
    hyp = [{"hypothesis": tn["hypothesis"], "first_look": f"{to['spec_a']} vs {to['spec_b']}", "first_look_diff": to["diff"],
            "first_look_p_holm": to["p_holm"], "corrected": f"{tn['spec_a']} vs {tn['spec_b']}", "corrected_diff": tn["diff"],
            "corrected_ci_low": tn["ci95"][0], "corrected_ci_high": tn["ci95"][1], "corrected_p_holm": tn["p_holm"],
            "corrected_supported": tn["supported"]} for to, tn in zip(old["tests"], test["tests"])]
    pd.DataFrame(hyp).to_csv(TAB / "crsp_test_first_vs_corrected_hypotheses.csv", index=False)
    write_experiment(OUT, name="CRSP first look (superseded: adjusted prices used as raw prices)", kind="diagnostic",
                     evidence="out-of-sample test, first look - superseded by the corrected run (Amendment 2)",
                     config={"prereg_sha256": old["prereg_sha256"], "frozen": {f: f"{c['spec']}|{c['rule']}" for f, c in old["frozen"]["families"].items()}},
                     metrics={f"{t['hypothesis']}_diff": t["diff"] for t in old["tests"]} | {f"{t['hypothesis']}_p_holm": t["p_holm"] for t in old["tests"]},
                     data={**data, "dataset_digest": FIRST_LOOK_DIGEST, "period": ["2013-01-01", "2024-12-31"]}, extra={"tests": old["tests"], "summary": {f: {k: v for k, v in s_.items() if not isinstance(v, dict)} for f, s_ in old["summary"].items()}}, qros=False)
    # ---- second look (dollar volume from adjusted close x adjusted volume) vs this run (Amendment 3)
    sec = json.loads((CRSP / "archive_v3_adjusted_dollar_volume" / "test_results.json").read_text())
    rows = []
    for fam, c in frozen["families"].items():
        sc = sec["frozen"]["families"][fam]
        rows.append({"family": fam, "second_look_config": f"{sc['spec']}|{sc['rule']}",
                     "second_look_sharpe": sec["summary"][fam]["sharpe"],
                     "second_look_costs_bps_yr": sec["summary"][fam]["cost_total_bps_yr"],
                     "second_look_n_trades": sec["summary"][fam]["n_trades"],
                     "corrected_config": f"{c['spec']}|{c['rule']}", "corrected_sharpe": test["summary"][fam]["sharpe"],
                     "corrected_costs_bps_yr": test["summary"][fam]["cost_total_bps_yr"],
                     "corrected_n_trades": test["summary"][fam]["n_trades"]})
    pd.DataFrame(rows).to_csv(TAB / "crsp_test_second_vs_corrected_families.csv", index=False)
    hyp = [{"hypothesis": tn["hypothesis"], "second_look": f"{ts['spec_a']} vs {ts['spec_b']}", "second_look_diff": ts["diff"],
            "second_look_ci_low": ts["ci95"][0], "second_look_ci_high": ts["ci95"][1], "second_look_p": ts["pvalue"],
            "second_look_p_holm": ts["p_holm"], "corrected": f"{tn['spec_a']} vs {tn['spec_b']}", "corrected_diff": tn["diff"],
            "corrected_ci_low": tn["ci95"][0], "corrected_ci_high": tn["ci95"][1], "corrected_p": tn["pvalue"],
            "corrected_p_holm": tn["p_holm"], "corrected_supported": tn["supported"]}
           for ts, tn in zip(sec["tests"], test["tests"])]
    pd.DataFrame(hyp).to_csv(TAB / "crsp_test_second_vs_corrected_hypotheses.csv", index=False)
    write_experiment(OUT, name="CRSP second look (superseded: dollar volume from adjusted close x adjusted volume)",
                     kind="diagnostic",
                     evidence="out-of-sample test, second look - superseded by the dollar-volume correction (Amendment 3)",
                     config={"prereg_sha256": sec["prereg_sha256"], "dollar_volume": "adjusted close x adjusted volume",
                             "frozen": {f: f"{c['spec']}|{c['rule']}" for f, c in sec["frozen"]["families"].items()}},
                     metrics={f"{t['hypothesis']}_diff": t["diff"] for t in sec["tests"]} | {f"{t['hypothesis']}_p_holm": t["p_holm"] for t in sec["tests"]},
                     data={**data, "dataset_digest": SECOND_LOOK_DIGEST, "period": ["2013-01-01", "2024-12-31"]},
                     extra={"tests": sec["tests"], "summary": {f: {k: v for k, v in s_.items() if not isinstance(v, dict)} for f, s_ in sec["summary"].items()}}, qros=False)
    # ---- validation and exploratory tables
    val = pd.read_csv(CRSP / "validation_table.csv")
    keep = ["split", "spec", "rule", "sharpe", "sharpe_se", "ann_return", "ann_vol", "max_drawdown", "n_trades",
            "win_rate", "median_holding_days", "cost_total_bps_yr", "borrow_bps_yr", "turnover_yr", "avg_gross_leverage"]
    val[[c for c in keep if c in val]].to_csv(TAB / "crsp_dev_validation.csv", index=False)
    ex = pd.read_csv(CRSP / "explore_table.csv")
    ex[[c for c in ["analysis", "family", "spec", "rule", "costs", "cost_mult", "execution"] + keep[3:] if c in ex]].to_csv(
        TAB / "crsp_test_exploratory.csv", index=False)
    diag = pd.read_csv(CRSP / "test_pair_diagnostics.csv")
    hq = []
    for a in ["KF-MLE", "KF-d1e-06", "KF-d1e-05", "KF-d0.0001", "KF-d0.001", "KF-d0.01", "KF-d0.1", "CHAN-d0.0001",
              "KF-SPREAD", "ROLL60", "ROLL120", "STATIC"]:
        hq.append({"model": a, "vs": "ROLL250", **hedge_quality_tests(diag, a, "ROLL250")})
    pd.DataFrame(hq).to_csv(TAB / "crsp_test_hedge_quality.csv", index=False)
    mle = diag[diag["spec"] == "KF-MLE"]
    s7 = {"delta_quantiles": mle["info_delta"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict(),
          "share_delta_above_1e6": float((mle["info_delta"] > 1e6).mean()), "n": int(len(mle))}
    (TAB / "crsp_test_mle_process_noise.json").write_text(json.dumps(s7, indent=1, default=float))
    pairs = pd.read_csv(CRSP / "test_pairs.csv")
    pd.DataFrame([{"n_pair_windows": len(pairs), "share_eg_p_below_5pct": float((pairs.eg_pvalue < 0.05).mean()),
                   "share_with_break_alarm": float(pairs.first_alarm.notna().mean()),
                   "median_formation_half_life": float(pairs.ou_half_life.median()),
                   "median_corr": float(pairs["corr"].median())}]).to_csv(TAB / "crsp_test_pairs_summary.csv", index=False)
    # ---- synthetic
    syn = pd.read_csv(ROOT / "results" / "synthetic" / "syn_tracking_trading.csv")
    agg = syn.groupby(["dgp", "spec"]).agg(beta_rmse=("beta_rmse", "mean"), hedged_var=("hedged_var", "mean"),
                                           sharpe_gross=("sharpe_gross", "mean"), sharpe_net=("sharpe_net", "mean"),
                                           n_trades=("n_trades", "mean"), n_seeds=("seed", "nunique")).reset_index()
    agg.to_csv(TAB / "synthetic_tracking_trading.csv", index=False)
    br = syn[syn["scenario"].isin(["break", "breakdown"])].groupby(["scenario", "spec"])[
        ["n_trades_pre_break", "n_trades_post_break", "pnl_post_break_on_gross"]].mean().reset_index()
    br.to_csv(TAB / "synthetic_post_break.csv", index=False)
    det = pd.read_csv(ROOT / "results" / "synthetic" / "syn_detection_summary.csv")
    det.to_csv(TAB / "synthetic_break_detection.csv", index=False)
    sdata = {"dataset": "synthetic", "source": "kpt.data.synthetic.make_pair (seeded)", "licence": "generated",
             "dataset_digest": "synthetic-seeds-1000-1029-5000-5199-9000-9199"}
    write_experiment(OUT, name="Synthetic SYN1/SYN3: tracking and trading by data-generating process", kind="synthetic",
                     evidence="synthetic (known truth)", config={"dgps": sorted(agg["dgp"].unique().tolist()),
                                                                 "seeds": 30, "n": 1000, "n_form": 500},
                     metrics={"rows": int(len(agg))}, data=sdata, qros=False,
                     extra={"table": json.loads(agg.to_json(orient="records"))})
    write_experiment(OUT, name="Synthetic SYN2: break detection at matched false-alarm rate", kind="synthetic",
                     evidence="synthetic (known truth)", config={"false_alarm_target": 0.2, "window": 252,
                                                                 "break_day": 100, "seeds": 200},
                     metrics={"rows": int(len(det))}, data=sdata, qros=False,
                     extra={"table": json.loads(det.to_json(orient="records"))})
    # ---- case studies
    man = Manifest(ROOT / "data" / "raw" / "yahoo" / "manifest.json")
    ydata = {"dataset": "yahoo_daily", "source": "Yahoo Finance chart API (daily bars)",
             "licence": "personal research use; raw prices not redistributed", "dataset_digest": man.digest()}
    rows = []
    basket = None
    for fn in sorted((ROOT / "results" / "cases").glob("*.json")):
        r = json.loads(fn.read_text())
        if r.get("kind") == "basket":
            basket = r
            continue
        for fam, v in r["walk_forward"]["families"].items():
            rows.append({"pair": r["id"], "group": r["group"], "family": fam, "spec": v["spec"], "rule": v["rule"],
                         "start": r["start"], "end": r["end"], "net_sharpe": v["net"].get("sharpe"),
                         "gross_sharpe": v["gross"].get("sharpe"), "net_ann_return": v["net"].get("ann_return"),
                         "n_trades": v["net"].get("n_trades"), "max_drawdown": v["net"].get("max_drawdown")})
    cs = pd.DataFrame(rows)
    cs.to_csv(TAB / "case_studies_walk_forward.csv", index=False)
    write_experiment(OUT, name="Case studies: named pairs, frozen configurations, walk-forward", kind="case_study",
                     evidence="case study (hand-picked survivors; illustration, not evidence)",
                     config={"frozen": {f: f"{c['spec']}|{c['rule']}" for f, c in frozen["families"].items()},
                             "form_len": 504, "trade_len": 126,
                             "commission_price": "rawclose: Yahoo close with later splits undone (kpt.data.yahoo)"},
                     metrics={"n_pairs": int(cs["pair"].nunique()),
                              "median_net_sharpe": {f: float(g["net_sharpe"].median()) for f, g in cs.groupby("family")}},
                     data={**ydata, "period": [str(cs["start"].min()), str(cs["end"].max())]}, qros=False,
                     extra={"table": json.loads(cs.to_json(orient="records"))})
    if basket is not None:
        hs = {h["hedge"]: h for h in basket["hedge_summary"]}
        write_experiment(OUT, name="Case study: CAT against a basket of industrial peers (multivariate state space)",
                         kind="case_study", evidence="case study (hand-picked; analysis as hedge and signal, not traded)",
                         config={"target": basket["y"], "peers": basket["peers"], "form_len": 504, "trade_len": 126,
                                 "kalman_delta": 1e-3, "rolling_window": 250},
                         metrics={"windows": len(basket["hedge_windows"]),
                                  "kalman_basket_var_ratio_vs_single": hs["basket_kalman"]["median_var_ratio_vs_single_static"],
                                  "kalman_basket_share_better": hs["basket_kalman"]["share_better_than_single_static"],
                                  "static_basket_var_ratio_vs_single": hs["basket_static"]["median_var_ratio_vs_single_static"],
                                  "etf_var_ratio_vs_single": hs["etf_static"]["median_var_ratio_vs_single_static"],
                                  "share_eg_basket_below_5pct": basket["eg"]["share_p_below_5pct_basket"]},
                         data={**ydata, "period": [basket["start"], basket["end"]]}, qros=False,
                         extra={"hedge_summary": basket["hedge_summary"], "common_trend": {k: v for k, v in basket["common_trend"].items() if k not in ("z", "dates")}})
    idx = write_index(OUT)
    print("exported", idx)


if __name__ == "__main__":
    main()
