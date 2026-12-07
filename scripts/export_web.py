"""Build web/data/ (derived analytics only) for the terminal from results/ and exports/.

    python scripts/export_web.py

Every sentence with a number in overview.json is produced here from the result files, so the terminal cannot drift
from the study. Raw prices never leave results/ (the case payloads hold hedge ratios, z-scores, spreads and
backtest equity, not prices).
"""
import json
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kpt.data.provenance import Manifest, sha256_file, utc_now  # noqa: E402
from kpt.research.case_studies import clean  # noqa: E402
from kpt.version import __version__  # noqa: E402

WEB = ROOT / "web" / "data"
CRSP = ROOT / "results" / "crsp"
SYN = ROOT / "results" / "synthetic"
FAMS = ["kalman_hedge", "kalman_spread", "rolling", "static", "engle_granger"]
LABEL = {"kalman_hedge": "Kalman hedge", "kalman_spread": "Kalman spread", "rolling": "rolling OLS",
         "static": "static OLS", "engle_granger": "Engle-Granger"}


def pct(x: float) -> str:
    """Whole percent, half rounded up (as the terminal's Math.round does; f"{0.575:.0%}" would print 57%)."""
    return f"{np.floor(100 * float(x) + 0.5 + 1e-9):.0f}%"


def enc(values, scale: float, offset: float = 0.0, log: bool = False) -> dict:
    """Compact array encoding for the browser: int16 little-endian, base64. value = offset + q / scale
    (or 10 ** (q / scale) when log=True); q = -32768 marks a missing value. Decoded by dec() in web/app.js."""
    import base64
    a = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    if log:
        a = np.where(a > 0, np.log10(np.where(a > 0, a, 1.0)), np.nan)
    q = np.round((a - offset) * scale)
    q = np.where(np.isfinite(q), np.clip(q, -32767, 32767), -32768).astype("<i2")
    return {"enc": "i16b64", "scale": scale, "offset": offset, "log": log,
            "data": base64.b64encode(q.tobytes()).decode("ascii")}


def compact_case(r: dict) -> dict:
    g = r["kalman_grid"]
    for key, v in g["grid"].items():
        b = [x for x in v["beta"] if x is not None]
        off = round(float(np.median(b)), 2) if b else 0.0
        v["beta"] = enc(v["beta"], 2000.0, off)
        v["beta_sd"] = enc(v["beta_sd"], 1000.0, log=True)
        v["z"] = enc(v["z"], 100.0)
        v["band"] = enc(v["band"], 1000.0, log=True)
    b = r["breaks"]
    fs = [x for x in b["frozen_spread"] if x is not None]
    b["frozen_spread"] = enc(b["frozen_spread"], 10000.0, round(float(np.median(fs)), 2) if fs else 0.0)
    for k in ("page_pos", "page_neg"):
        b[k] = enc(b[k], 100.0)
    b["cusum"] = enc(b["cusum"], 10.0)
    b["cusum_upper"] = enc(b["cusum_upper"], 10.0)
    b["rolling_eg_p"] = enc(b["rolling_eg_p"], 10000.0)
    h = r["history"]
    for f, v in h.items():
        if isinstance(v, dict) and "beta" in v:
            bb = [x for x in v["beta"] if x is not None]
            v["beta"] = enc(v["beta"], 1000.0, round(float(np.median(bb)), 1) if bb else 0.0)
            v["z"] = enc(v["z"], 100.0)
    for v in r["walk_forward"]["families"].values():
        if v.get("equity_weekly"):
            v["equity_weekly"]["equity"] = enc(v["equity_weekly"]["equity"], 10000.0, 1.0)
    return r


def compact_basket(r: dict) -> dict:
    kw = r["kalman_weights"]
    for p_ in kw["w"]:
        kw["w"][p_] = enc(kw["w"][p_], 1000.0)
        kw["w_sd"][p_] = enc(kw["w_sd"][p_], 1000.0, log=True)
    r["kalman_spread"]["z"] = enc(r["kalman_spread"]["z"], 100.0)
    r["kalman_spread"]["band"] = enc(r["kalman_spread"]["band"], 1000.0, log=True)
    for c in r["common_trend"]["z"]:
        r["common_trend"]["z"][c] = enc(r["common_trend"]["z"][c], 100.0)
    return r


def weekly(daily: pd.DataFrame) -> dict:
    d = daily[["date", "equity"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    w = d.set_index("date")["equity"].resample("W-FRI").last().dropna()
    return {"dates": [str(x.date()) for x in w.index], "equity": (w / w.iloc[0]).round(5).tolist()}


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((ROOT / "configs" / "frozen_test_config.json").read_text())["families"]
    test = json.loads((CRSP / "test_results.json").read_text())
    first = json.loads((CRSP / "archive_v2_adjusted_prices" / "test_results.json").read_text())
    second = json.loads((CRSP / "archive_v3_adjusted_dollar_volume" / "test_results.json").read_text())
    summ = test["summary"]
    tests = test["tests"]
    # Amendment 3 (reports/REPORT.md section 11): what the dollar-volume correction changed, from the result files
    s_fam = second["frozen"]["families"]
    same_frozen = all((s_fam[f]["spec"], s_fam[f]["rule"]) == (frozen[f]["spec"], frozen[f]["rule"]) for f in FAMS)
    same_n = all(second["summary"][f]["n_trades"] == summ[f]["n_trades"] for f in FAMS)
    move = max(abs(summ[f]["sharpe"] - second["summary"][f]["sharpe"]) for f in FAMS)
    verdicts = [x["supported"] for x in second["tests"]] == [x["supported"] for x in tests]
    # the exploratory test-period backtests (S1, S2, S3, S6) moved more than the registered ones: say how much
    ex = pd.read_csv(CRSP / "explore_table.csv")
    ex_second = pd.read_csv(CRSP / "archive_v3_adjusted_dollar_volume" / "explore_table.csv")
    keys = ["analysis", "spec", "rule", "costs", "family", "cost_mult", "execution"]
    pair = ex.assign(**{k: ex[k].astype(str) for k in keys}).merge(
        ex_second.assign(**{k: ex_second[k].astype(str) for k in keys}), on=keys, how="outer",
        suffixes=("", "_second"), indicator=True, validate="one_to_one")
    if not (pair["_merge"] == "both").all():
        raise SystemExit("explore_table.csv rows differ from the archived second look's")
    emove = float((pair["sharpe"] - pair["sharpe_second"]).abs().max())
    e_same_n = bool((pair["n_trades"] == pair["n_trades_second"]).all())
    amendment3 = (
        "Amendment 3 (5 Dec 2026): the impact cost and the cost-aware threshold had used adjusted close x adjusted "
        "volume as dollar volume, which understated traded value before spin-offs; it is now |PRC| x VOL. "
        + ("Validation froze the same configurations" if same_frozen else "Validation froze different configurations")
        + (", the test made the same number of trades" if same_n else ", trade counts changed")
        + f" and no registered strategy's test Sharpe ratio moved by more than {np.ceil(move * 1000) / 1000:.3f}"
        + f" (exploratory backtests on the test years: at most {np.ceil(emove * 1000) / 1000:.3f}, "
        + ("same trade counts)" if e_same_n else "trade counts changed)")
        + ("; the hypothesis results are unchanged. The test split has now been evaluated three times."
           if verdicts else "; a hypothesis result changed. The test split has now been evaluated three times."))
    val = pd.read_csv(CRSP / "validation_table.csv")
    hq = pd.read_csv(ROOT / "exports" / "tables" / "crsp_test_hedge_quality.csv")
    s7 = json.loads((ROOT / "exports" / "tables" / "crsp_test_mle_process_noise.json").read_text())
    pairs_sum = pd.read_csv(ROOT / "exports" / "tables" / "crsp_test_pairs_summary.csv").iloc[0].to_dict()

    test_equity = {}
    for f, c in frozen.items():
        d = pd.read_parquet(CRSP / "daily" / f"test__{c['spec']}__{c['rule']}.parquet")
        test_equity[f] = weekly(d)

    specs = ["STATIC", "EG", "ROLL60", "ROLL120", "ROLL250", "KF-MLE", "KF-d1e-06", "KF-d1e-05", "KF-d0.0001",
             "KF-d0.001", "KF-d0.01", "KF-d0.1", "CHAN-d0.0001", "KF-SPREAD"]
    vv = val[val["split"] == "val"]
    validation = {"specs": specs, "val": {s: {r: (None if pd.isna(x) else float(x)) for r, x in
                                              vv[vv["spec"] == s].set_index("rule")["sharpe"].items()} for s in specs}}
    kspecs = [s for s in specs if s.startswith(("KF-d", "KF-MLE", "CHAN"))]
    kv = val[val["spec"].isin(kspecs)].pivot_table(index="spec", columns="split", values="sharpe", aggfunc="max")
    rho = float(kv["dev"].rank().corr(kv["val"].rank()))
    dev_top, val_top = kv["dev"].idxmax(), kv["val"].idxmax()
    if dev_top == val_top:
        moved = (kv["dev"].rank(ascending=False) - kv["val"].rank(ascending=False)).abs().idxmax()
        validation["note"] = (
            f"Development (1995-2004) picked the same Kalman setting ({val_top}: Sharpe {kv.loc[val_top, 'dev']:.2f} there, "
            f"{kv.loc[val_top, 'val']:.2f} on validation) but reordered the rest (rank correlation {rho:.2f}; {moved} ranked "
            f"{int(kv['dev'].rank(ascending=False)[moved])} on development and {int(kv['val'].rank(ascending=False)[moved])} "
            f"on validation). Agreement between the two selection periods did not carry into the test split "
            f"({summ['kalman_hedge']['sharpe']:.2f}).")
    else:
        validation["note"] = (f"Development (1995-2004) would have picked {dev_top} instead of {val_top} (rank correlation "
                              f"{rho:.2f} across Kalman settings): selection on noisy Sharpe ratios.")

    s12 = ex[ex["analysis"].str.startswith("S1/S2")]
    deltas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    dnames = ["KF-d1e-06", "KF-d1e-05", "KF-d0.0001", "KF-d0.001", "KF-d0.01", "KF-d0.1"]
    get = lambda spec, costs: float(s12[(s12["spec"] == spec) & (s12["costs"] == costs)]["sharpe"].iloc[0])  # noqa: E731
    mle_med = float(s7["delta_quantiles"]["0.5"])
    delta_curve = {"deltas": deltas, "net": [get(s, "net") for s in dnames], "gross": [get(s, "gross") for s in dnames],
                   "mle_x": min(max(mle_med, 1e-6), 1.0), "mle_net": get("KF-MLE", "net"), "mle_gross": get("KF-MLE", "gross")}
    cm = ex[ex["analysis"] == "S1 cost multiplier"]
    cost_curve = {"mult": sorted(cm["cost_mult"].unique().tolist())}
    for f in FAMS:
        g = cm[cm["family"] == f].sort_values("cost_mult")
        if len(g):
            cost_curve[f] = g["sharpe"].round(4).tolist()
    other = []
    for _, r in ex[ex["analysis"] == "S3 break exit"].iterrows():
        other.append({"check": "S3 exit + no re-entry after a break alarm", "family": r["family"], "variant": f"{r['spec']} / {r['rule']}",
                      "sharpe": r["sharpe"], "n_trades": int(r["n_trades"])})
    for _, r in ex[ex["analysis"] == "S6 execution"].iterrows():
        other.append({"check": "S6 execution timing", "family": r["family"], "variant": f"fill at {r['execution'].replace('_', ' ')}",
                      "sharpe": r["sharpe"], "n_trades": int(r["n_trades"])})
    for f in FAMS:
        other.append({"check": "baseline (fill at next open)", "family": f, "variant": f"{frozen[f]['spec']} / {frozen[f]['rule']}",
                      "sharpe": summ[f]["sharpe"], "n_trades": int(summ[f]["n_trades"])})

    # synthetic
    syn = pd.read_csv(SYN / "syn_tracking_trading.csv")
    dgps = sorted(syn["dgp"].unique().tolist())
    sspecs = ["STATIC", "ROLL60", "ROLL120", "ROLL250", "KF-MLE", "KF-d0.0001", "KF-d0.001", "KF-d0.01", "KF-d0.1",
              "KF-SPREAD", "ORACLE-KF"]
    rm = syn.pivot_table(index="spec", columns="dgp", values="beta_rmse", aggfunc="mean").reindex(index=sspecs, columns=dgps)
    sh = syn.pivot_table(index="spec", columns="dgp", values="sharpe_net", aggfunc="mean").reindex(index=sspecs[:-1], columns=dgps)
    det = pd.read_csv(SYN / "syn_detection_summary.csv")
    pb = syn[syn["scenario"].isin(["break", "breakdown"])].groupby(["scenario", "spec"])[
        ["n_trades_pre_break", "n_trades_post_break", "pnl_post_break_on_gross"]].mean().reset_index()
    synthetic = {"dgps": dgps, "specs": sspecs, "rmse": rm.round(4).where(rm.notna(), None).values.tolist(),
                 "sharpe": sh.round(3).where(sh.notna(), None).values.tolist(), "sharpe_specs": sspecs[:-1],
                 "detection": json.loads(det.to_json(orient="records")), "post_break": json.loads(pb.to_json(orient="records"))}
    synthetic["specs_sharpe"] = sspecs[:-1]

    # findings with numbers from the files
    t = {x["hypothesis"]: x for x in tests}
    hq_i = hq.set_index("model")
    kf3 = hq_i.loc["KF-d0.001"]
    rm_rw = syn[syn["dgp"].str.startswith("rw_beta_q_beta=0.002")].groupby("spec")["beta_rmse"].mean()
    det_i = det.set_index(["scenario", "monitor"])
    mle_bd = det_i.loc[("breakdown", "Page CUSUM on Kalman innovations (MLE)"), "detect_within_126d"]
    ou_bd = det_i.loc[("breakdown", "Page CUSUM on OU innovations (frozen formation spread)"), "detect_within_126d"]
    bde_null = det_i.loc[("constant", "BDE CUSUM 5% test (textbook bounds, not calibrated)"), "false_alarm_252d"]
    gross = {f: float(cm[(cm["family"] == f) & (cm["cost_mult"] == 0.0)]["sharpe"].iloc[0]) for f in FAMS}
    cost_take = [gross[f] - summ[f]["sharpe"] for f in FAMS]
    s6c = ex[(ex["analysis"] == "S6 execution") & (ex["execution"] == "same_close")]
    close_gain = {r["family"]: float(r["sharpe"]) - summ[r["family"]]["sharpe"] for _, r in s6c.iterrows()}
    cg_top = max(close_gain, key=close_gain.get)
    findings = [
        {"q": "When does a Kalman hedge ratio beat rolling OLS?",
         "a": (f"At hedging, consistently: on the CRSP test split a Kalman hedge (delta 1e-3) lowered the variance of next-day "
               f"hedged returns versus 250-day rolling OLS in {pct(kf3['share_a_better'])} of {int(kf3['n'])} pair-windows "
               f"(median ratio {kf3['median_var_ratio']:.3f}, t {kf3['t_log_ratio']:.1f}). On synthetic pairs with a drifting "
               f"hedge ratio its tracking error was {rm_rw.get('KF-MLE', np.nan):.3f} vs {rm_rw.get('ROLL120', np.nan):.3f} for "
               f"120-day rolling OLS. Rolling windows estimate the slope from too little variation in the hedge leg."),
         "evidence": "test split (exploratory) + synthetic"},
        {"q": "Does it improve out-of-sample Sharpe?",
         "a": (f"No. Pre-registered on 2013-2024: Kalman hedge {t['H1']['sharpe_a']:.2f} vs rolling OLS {t['H1']['sharpe_b']:.2f} "
               f"(difference {t['H1']['diff']:+.2f}, Holm p {t['H1']['p_holm']:.2f}); vs static {t['H2']['diff']:+.2f} "
               f"(Holm p {t['H2']['p_holm']:.2f}); Kalman spread vs rolling {t['H3']['diff']:+.2f} "
               f"(Holm p {t['H3']['p_holm']:.2f}). "
               f"None supported. The validation winner (Sharpe {frozen['kalman_hedge']['val_sharpe']:.2f}) fell to "
               f"{summ['kalman_hedge']['sharpe']:.2f}. (Corrected run, the third evaluation of the test split; the first "
               f"look, with the adjusted-price bug, had {first['tests'][0]['sharpe_a']:.2f} vs "
               f"{first['tests'][0]['sharpe_b']:.2f}.)"),
         "evidence": "out-of-sample test"},
        {"q": "How sensitive is it to process noise?",
         "a": (f"Very. Test net Sharpe ranges from {min(delta_curve['net']):.2f} to {max(delta_curve['net']):.2f} across "
               f"delta = 1e-6 ... 1e-1, and maximum likelihood ({delta_curve['mle_net']:.2f} net) puts the noise at a median "
               f"q/h of {mle_med:.0f} ({pct(s7['share_delta_above_1e6'])} of fits run off above 1e6): the likelihood rewards a "
               f"filter that absorbs the mean reversion it is supposed to trade."),
         "evidence": "test split (exploratory)"},
        {"q": "Can it detect structural breaks?",
         "a": (f"An adaptive filter mostly follows a broken relationship: when cointegration dies, a Page CUSUM on the MLE "
               f"filter's innovations detects {pct(mle_bd)} within 126 days at a 20% false-alarm rate, against {pct(ou_bd)} "
               f"for the same monitor on a frozen formation spread. Textbook CUSUM rejects {pct(bde_null)} of stable pairs "
               f"(persistent spreads violate its iid assumption). In the CRSP test windows the monitor fired in "
               f"{pct(pairs_sum['share_with_break_alarm'])} of pairs; exiting on it did not help reliably."),
         "evidence": "synthetic + test split (exploratory)"},
        {"q": "Does the apparent improvement survive trading costs?",
         "a": (f"There is little to survive: gross test Sharpe was {gross['kalman_hedge']:.2f} (Kalman hedge), "
               f"{gross['rolling']:.2f} (rolling), {gross['static']:.2f} (static), {gross['kalman_spread']:.2f} (Kalman spread). "
               f"Costs then take {min(cost_take):.2f}-{max(cost_take):.2f} of Sharpe; the high-turnover MLE filter goes from "
               f"{delta_curve['mle_gross']:.2f} gross to {delta_curve['mle_net']:.2f} net. Filling at the signal's own close "
               f"instead of the next open would have added {min(close_gain.values()):+.2f} to "
               f"{max(close_gain.values()):+.2f} of illusory Sharpe ({close_gain[cg_top]:+.2f} for the "
               f"{LABEL[cg_top]})."),
         "evidence": "test split (exploratory)"},
    ]
    yman = Manifest(ROOT / "data" / "raw" / "yahoo" / "manifest.json")
    crsp_fn = ROOT / "data" / "processed" / "crsp_study.npz"
    overview = {
        "generated_at": utc_now(), "package_version": __version__,
        "prereg_sha256": json.loads((ROOT / "configs" / "frozen_test_config.json").read_text())["prereg_sha256"],
        "question": "Can dynamically estimated (Kalman-filter) hedge ratios find more attractive relative-value trades than static or rolling regression, out of sample and after realistic costs?",
        "answer": ("Not in this test. Kalman filters estimate hedge ratios better (lower hedged-return variance, smaller "
                   "tracking error) but that does not become better trading: none of the three pre-registered comparisons "
                   "is significant, results swing with the process-noise setting, maximum likelihood picks the "
                   "worst setting for trading, and an adaptive filter tends to follow a broken relationship rather than flag it."),
        "frozen": frozen, "test_summary": {f: {k: v for k, v in s.items() if not isinstance(v, dict)} for f, s in summ.items()},
        "tests": tests, "test_equity": test_equity, "findings": findings, "validation": validation,
        "delta_curve": delta_curve,
        "mle_note": (f"Maximum likelihood sits far outside this range (median q/h {mle_med:.0f}); it is drawn at the right edge. "
                     f"Exploratory: validation froze {frozen['kalman_hedge']['spec']} for the Kalman hedge."),
        "amendment": {
            "text": ("Corrected run (Amendment 2, 3 Dec 2026). The first run used split-adjusted prices where raw prices "
                     "belong: in the $5 candidate filter (a look-ahead that dropped future heavy splitters) and in "
                     "per-share commissions; delisting days used CRSP's monthly delisting return. With raw prices and "
                     "daily delisting returns the study was re-validated and the test split evaluated a second time "
                     "(recorded in the holdout ledger). Conclusions are unchanged. " + amendment3),
            "first_look": [{"hypothesis": t_["hypothesis"], "a": t_["spec_a"], "b": t_["spec_b"], "diff": t_["diff"],
                            "p_holm": t_["p_holm"]} for t_ in first["tests"]]},
        "cost_curve": cost_curve, "hedge_quality": json.loads(hq.to_json(orient="records")), "other": other,
        "synthetic": synthetic, "pairs_summary": pairs_sum,
        "provenance": [
            {"name": "CRSP (licensed)", "what": "Daily stock file, S&P 500 membership history, delisting returns, closing quotes; 1990-2024; 370 securities in the target industries.",
             "licence": "WRDS/CRSP licence: raw data are never published; only derived results (strategy returns, statistics).",
             "digest": sha256_file(crsp_fn)[:16] if crsp_fn.exists() else None},
            {"name": "Yahoo daily bars", "what": "Adjusted daily OHLCV for 43 tickers, 2005-01-03 to 2026-11-27, for the named case-study pairs and the CAT basket; per-share commissions use the traded price rebuilt from the split events.",
             "licence": "Personal research use; prices are not redistributed (only hedge ratios, z-scores, spreads, backtest equity).",
             "digest": yman.digest()},
            {"name": "Synthetic", "what": "Seeded generators with known hedge ratios, spreads and break dates (constant, random-walk, break, breakdown, partial cointegration, cyclical).",
             "licence": "Generated by kpt.data.synthetic; reproducible from the seeds.", "digest": "seeds 1000-1029, 5000-5199, 9000-9199"},
        ],
    }
    (WEB / "overview.json").write_text(json.dumps(clean(overview), allow_nan=False), encoding="utf-8")

    # pairs
    (WEB / "pairs").mkdir(exist_ok=True)
    rows = []
    for fn in sorted((ROOT / "results" / "cases").glob("*.json")):
        r = json.loads(fn.read_text(encoding="utf-8"))
        if r.get("kind") == "basket":
            ct = {a["ticker"]: a for a in r["common_trend"]["assets"]}
            rows.append({"id": r["id"], "file": fn.name, "group": r["group"], "kind": "basket", "start": r["start"],
                         "end": r["end"], "eg_p": r["eg"]["median_p_basket"], "z_now": r["kalman_spread"]["z"][-1],
                         "half_life": ct[r["y"]]["half_life"], "tradable": False, "sharpe": {}})
            (WEB / "pairs" / fn.name).write_text(json.dumps(compact_basket(r), allow_nan=False, separators=(",", ":")),
                                                 encoding="utf-8")
            continue
        for fam in r["walk_forward"]["families"].values():   # trade lists are long; the terminal shows summaries
            fam.pop("trades", None)
            fam.pop("periods", None)
        op = r["opportunity"].get("kalman_hedge", {})
        (WEB / "pairs" / fn.name).write_text(json.dumps(compact_case(r), allow_nan=False, separators=(",", ":")),
                                             encoding="utf-8")
        rows.append({"id": r["id"], "file": fn.name, "group": r["group"], "start": r["start"], "end": r["end"],
                     "eg_p": r["eg_last2y"]["pvalue"], "z_now": op.get("z_signal"), "half_life": op.get("half_life"),
                     "tradable": bool(op.get("tradable")),
                     "sharpe": {f: v["net"].get("sharpe") if v["net"].get("n_trades") else None
                                for f, v in r["walk_forward"]["families"].items()}})
    order = {"Semiconductors": 0, "Technology": 1, "Industrials": 2, "Controls": 3}
    rows.sort(key=lambda x: (order.get(x["group"], 9), x["id"]))
    (WEB / "pairs" / "index.json").write_text(json.dumps(clean({"pairs": rows}), allow_nan=False), encoding="utf-8")

    # downloads: copy the standard exports
    dl = WEB / "downloads"
    (dl / "tables").mkdir(parents=True, exist_ok=True)
    for p in [p for p in dl.rglob("*") if p.is_file()]:   # regenerated below: experiments no longer exported go
        p.unlink()
    idx = json.loads((ROOT / "exports" / "index.json").read_text())
    exps = []
    for e in idx["experiments"]:
        files = [e["file"]]
        env = json.loads((ROOT / "exports" / e["file"]).read_text())
        files += [v for k, v in env.get("files", {}).items() if not k.endswith("sha256")]
        for f in files:
            shutil.copy2(ROOT / "exports" / f, dl / f)
        exps.append({"experiment_id": e["experiment_id"], "name": e["name"], "evidence": e["evidence"], "files": files})
    tables = []
    for f in sorted((ROOT / "exports" / "tables").glob("*")):
        shutil.copy2(f, dl / "tables" / f.name)
        tables.append(f.name)
    shutil.copy2(ROOT / "exports" / "index.json", dl / "index_full.json")
    (dl / "index.json").write_text(json.dumps({"experiments": exps, "tables": tables}, indent=1), encoding="utf-8")
    total = sum(p.stat().st_size for p in WEB.rglob("*") if p.is_file())
    print(f"web/data written: {total / 1e6:.2f} MB, {len(rows)} pairs, {len(exps)} experiments")


if __name__ == "__main__":
    main()
