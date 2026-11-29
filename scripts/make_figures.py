"""Static figures for reports/REPORT.md and the website cover (light theme, dataviz reference palette)."""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
C = {"kalman_hedge": "#2a78d6", "static": "#eb6834", "rolling": "#1baf7a", "kalman_spread": "#eda100",
     "engle_granger": "#e87ba4"}
LAB = {"kalman_hedge": "Kalman hedge", "static": "Static OLS", "rolling": "Rolling OLS", "kalman_spread": "Kalman spread",
       "engle_granger": "Engle-Granger"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "text.parse_math": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
CRSP = ROOT / "results" / "crsp"
frozen = json.loads((ROOT / "configs" / "frozen_test_config.json").read_text())["families"]

# 1. test equity
fig, ax = plt.subplots(figsize=(8, 3.6))
for f in ["kalman_hedge", "kalman_spread", "rolling", "static", "engle_granger"]:
    c = frozen[f]
    d = pd.read_parquet(CRSP / "daily" / f"test__{c['spec']}__{c['rule']}.parquet")
    ax.plot(pd.to_datetime(d["date"]), d["equity"] / d["equity"].iloc[0], color=C[f], lw=1.8, label=f"{LAB[f]} ({c['spec']})")
ax.axhline(1, color="#c3c2b7", lw=0.8)
ax.set_ylabel("equity (start = 1)")
ax.set_title("CRSP test 2013-2024, frozen configurations, net of costs", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "test_equity.png", dpi=160)

# 2. process-noise sensitivity
ex = pd.read_csv(CRSP / "explore_table.csv")
s = ex[ex["analysis"].str.startswith("S1/S2")]
deltas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
names = ["KF-d1e-06", "KF-d1e-05", "KF-d0.0001", "KF-d0.001", "KF-d0.01", "KF-d0.1"]
get = lambda sp, c: float(s[(s["spec"] == sp) & (s["costs"] == c)]["sharpe"].iloc[0])  # noqa: E731
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(deltas, [get(n, "net") for n in names], "-o", color=C["kalman_hedge"], lw=2, ms=6, label="net")
ax.plot(deltas, [get(n, "gross") for n in names], ":o", color=C["kalman_hedge"], lw=2, ms=6, label="gross")
ax.scatter([0.3], [get("KF-MLE", "net")], marker="D", s=50, color=C["static"], zorder=5, label="maximum likelihood (net)")
ax.annotate("MLE: median q/h = 56", (0.3, get("KF-MLE", "net")), xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=INK2)
ax.set_xscale("log")
ax.axhline(0, color="#c3c2b7", lw=0.8)
ax.set_xlabel("process noise delta = q / h")
ax.set_ylabel("test Sharpe")
ax.set_title("Kalman hedge: test Sharpe vs process noise (exploratory)", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "delta_sensitivity.png", dpi=160)

# 3. hedge quality
hq = pd.read_csv(ROOT / "exports" / "tables" / "crsp_test_hedge_quality.csv")
fig, ax = plt.subplots(figsize=(7.2, 3.4))
col = [C["rolling"] if m.startswith("ROLL") else C["static"] if m == "STATIC" else C["kalman_spread"] if m == "KF-SPREAD"
       else C["kalman_hedge"] for m in hq["model"]]
ax.bar(range(len(hq)), hq["median_var_ratio"], color=col, width=0.7)
ax.axhline(1, color=INK2, lw=0.8)
ax.set_xticks(range(len(hq)), hq["model"], rotation=35, ha="right", fontsize=8.5)
ax.set_ylim(0.85, 1.15)
ax.set_ylabel("hedged variance / ROLL250")
ax.set_title("One-step hedged-return variance vs 250-day rolling OLS (480 test pair-windows)", loc="left", fontsize=10.5, color=INK)
fig.tight_layout()
fig.savefig(OUT / "hedge_quality.png", dpi=160)

# 4. synthetic: tracking a random-walk hedge ratio (one seed) - also the website cover
from kpt.data.synthetic import make_pair  # noqa: E402
from kpt.signals.hedges import build_model  # noqa: E402
sp = make_pair("rw_beta", n=1000, seed=1003, q_beta=0.002)
t = np.arange(1000)
fig, ax = plt.subplots(figsize=(8, 3.6))
kf = build_model("KF-MLE").compute(sp.y, sp.x, 500)
ro = build_model("ROLL120").compute(sp.y, sp.x, 500)
st = build_model("STATIC").compute(sp.y, sp.x, 500)
ax.fill_between(t, kf.beta - 2 * kf.beta_sd, kf.beta + 2 * kf.beta_sd, color=C["kalman_hedge"], alpha=0.15, lw=0)
ax.plot(t, ro.beta, color=C["rolling"], lw=1.2, label="rolling OLS (120 days)")
ax.plot(t, st.beta, color=C["static"], lw=1.6, label="static OLS")
ax.plot(t, kf.beta, color=C["kalman_hedge"], lw=1.8, label="Kalman filter (95% band)")
ax.plot(t, sp.beta, color=INK, lw=1.4, ls="--", label="true hedge ratio")
ax.axvline(500, color=MUTED, lw=0.8, ls=":")
ax.set_ylim(np.nanmin(sp.beta[100:]) - 0.25, np.nanmax(sp.beta[100:]) + 0.25)
ax.set_xlabel("trading day (formation | trading)")
ax.set_ylabel("hedge ratio")
ax.set_title("Synthetic pair with a drifting hedge ratio: what each estimator sees in real time", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "synthetic_tracking.png", dpi=160)
fig.savefig(OUT / "cover.png", dpi=110)

# 5. break detection
det = pd.read_csv(ROOT / "exports" / "tables" / "synthetic_break_detection.csv")
d = det[(det["scenario"] == "breakdown") & det["detect_within_126d"].notna() & ~det["monitor"].str.contains("BDE|PELT")]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.barh(range(len(d)), d["detect_within_126d"], color=[C["kalman_hedge"] if "Kalman" in m else C["static"] for m in d["monitor"]], height=0.6)
ax.set_yticks(range(len(d)), d["monitor"], fontsize=8.5)
ax.set_xlim(0, 1)
ax.set_xlabel("share of breakdowns detected within 126 days (20% false-alarm rate)")
ax.set_title("When cointegration dies: which monitor notices?", loc="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(OUT / "break_detection.png", dpi=160)
print("figures:", sorted(p.name for p in OUT.glob("*.png")))
