"""Markdown tables for reports/REPORT.md, generated from exports/ (so the report cannot drift from the results)."""
import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
T = ROOT / "exports" / "tables"
out = []


def md(df, floatfmt=2):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" if df[c].dtype == object else "---:" for c in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else f"{v:.{floatfmt}f}")
            else:
                cells.append(str(v).replace("|", "\\|"))   # "STATIC|vol" would split the markdown cell
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


test = json.loads((ROOT / "results" / "crsp" / "test_results.json").read_text())
rows = []
for f, s in test["summary"].items():
    c = test["frozen"]["families"][f]
    rows.append({"family": f, "config": f"{c['spec']} / {c['rule']}", "val Sharpe": c["val_sharpe"], "test Sharpe": s["sharpe"],
                 "s.e.": s["sharpe_se"], "ann. return %": 100 * s["ann_return"], "vol %": 100 * s["ann_vol"],
                 "max DD %": 100 * s["max_drawdown"], "trades": int(s["n_trades"]), "win %": 100 * s["win_rate"],
                 "costs bp/yr": s["cost_total_bps_yr"], "borrow bp/yr": s["borrow_bps_yr"], "turnover/yr": s["turnover_yr"]})
out += ["## T1. Test split (2013-2024), frozen configurations, net of costs", md(pd.DataFrame(rows))]
tt = pd.DataFrame([{"H": t["hypothesis"], "A": f"{t['a']} ({t['spec_a']})", "B": f"{t['b']} ({t['spec_b']})", "SR A": t["sharpe_a"],
                    "SR B": t["sharpe_b"], "diff": t["diff"], "CI low": t["ci95"][0], "CI high": t["ci95"][1], "p": t["pvalue"],
                    "Holm p": t["p_holm"], "corr": t["corr"], "supported": t["supported"]} for t in test["tests"]])
out += ["## T2. Pre-registered hypotheses", md(tt)]
v = pd.read_csv(T / "crsp_dev_validation.csv")
piv = v.pivot_table(index="spec", columns=["split", "rule"], values="sharpe").round(2)
piv.columns = [f"{a} {b}" for a, b in piv.columns]
out += ["## T3. Development and validation Sharpe ratios (net) by model and rule", md(piv.reset_index())]
ex = pd.read_csv(T / "crsp_test_exploratory.csv")
s12 = ex[ex["analysis"].str.startswith("S1/S2")].pivot_table(index="spec", columns="costs", values=["sharpe", "n_trades"])
s12.columns = [f"{a} {b}" for a, b in s12.columns]
s12 = s12.reset_index()[["spec", "sharpe gross", "sharpe net", "n_trades net"]]
out += ["## T4. Test split, every model with the frozen Kalman rule (exploratory S1/S2)", md(s12)]
cm = ex[ex["analysis"] == "S1 cost multiplier"].pivot_table(index="family", columns="cost_mult", values="sharpe")
cm.columns = [f"x{c:g}" for c in cm.columns]
out += ["## T5. Test Sharpe by cost multiplier (exploratory S1)", md(cm.reset_index())]
o = ex[ex["analysis"].isin(["S3 break exit", "S6 execution"])][["analysis", "family", "spec", "rule", "execution", "sharpe", "n_trades"]].fillna("")
out += ["## T6. Break-alarm exits and execution timing (exploratory S3, S6)", md(o)]
hq = pd.read_csv(T / "crsp_test_hedge_quality.csv")[["model", "vs", "n", "share_a_better", "median_var_ratio", "t_log_ratio"]]
out += ["## T7. Hedge quality: one-step hedged-return variance vs ROLL250 (exploratory S4)", md(hq, 3)]
syn = pd.read_csv(T / "synthetic_tracking_trading.csv")
r = syn.pivot_table(index="spec", columns="dgp", values="beta_rmse").round(3)
out += ["## T8. Synthetic: hedge-ratio tracking RMSE (mean of 30 seeds)", md(r.reset_index(), 3)]
s = syn.pivot_table(index="spec", columns="dgp", values="sharpe_net").round(2)
out += ["## T9. Synthetic: net Sharpe by data-generating process (mean of 30 seeds)", md(s.reset_index())]
det = pd.read_csv(T / "synthetic_break_detection.csv")
out += ["## T10. Synthetic: break detection at a matched 20% false-alarm rate (200 seeds per scenario)", md(det, 2)]
pb = pd.read_csv(T / "synthetic_post_break.csv")
out += ["## T11. Synthetic: trading before and after a break (mean per pair)", md(pb, 3)]
cs = pd.read_csv(T / "case_studies_walk_forward.csv")
cpiv = cs.pivot_table(index=["group", "pair"], columns="family", values="net_sharpe").round(2).reset_index()
out += ["## T12. Case studies: walk-forward net Sharpe with the frozen configurations (illustration only)", md(cpiv)]
fh = pd.read_csv(T / "crsp_test_first_vs_corrected_hypotheses.csv")
fh = fh[["hypothesis", "first_look", "first_look_diff", "first_look_p_holm", "corrected", "corrected_diff",
         "corrected_ci_low", "corrected_ci_high", "corrected_p_holm", "corrected_supported"]]
out += ["## T13. Amendment 2: pre-registered hypotheses, first look (adjusted-price bug) vs corrected run", md(fh)]
ff = pd.read_csv(T / "crsp_test_first_vs_corrected_families.csv")
out += ["## T14. Amendment 2: frozen configuration and test Sharpe per family, first look vs corrected run", md(ff)]
bh = pd.read_csv(T / "case_cat_basket_hedges.csv")
out += ["## T15. CAT basket (analysis only): next-day hedged-return variance over 40 walk-forward windows", md(bh, 3)]
bc = pd.read_csv(T / "case_cat_basket_common_trend.csv")
out += ["## T16. CAT basket (analysis only): common-trend model, loadings and AR(1) deviations", md(bc, 3)]
sh = pd.read_csv(T / "crsp_test_second_vs_corrected_hypotheses.csv")
out += ["## T17. Amendment 3: pre-registered hypotheses, second look (dollar volume from adjusted close x adjusted "
        "volume) vs corrected run", md(sh, 4)]
sf = pd.read_csv(T / "crsp_test_second_vs_corrected_families.csv")
out += ["## T18. Amendment 3: test Sharpe, costs and trades per family, second look vs corrected run", md(sf, 4)]
(ROOT / "reports" / "tables.md").write_text("# Report tables (generated by scripts/make_report_tables.py)\n\n" + "\n\n".join(out) + "\n", encoding="utf-8")
print("tables:", len(out) // 2)
