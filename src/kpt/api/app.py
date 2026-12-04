"""FastAPI service: precomputed results + live Kalman computations. Runs without the central platform.

    uvicorn kpt.api.app:app --port 8820        (or: kpt serve)

Endpoints (all JSON; documented in docs/API.md):
    GET  /api/health                         status, package and model versions
    GET  /api/project                        machine-readable project metadata (project.json)
    GET  /api/experiments                    exported experiment index (exports/index.json)
    GET  /api/experiments/{experiment_id}    one exported experiment envelope
    GET  /api/pairs                          case-study pairs with summary statistics
    GET  /api/pairs/{y}/{x}                  full case-study payload for one pair
    GET  /api/pairs/{y}/{x}/kalman           live Kalman hedge on the locally cached prices (any delta / noise)
    POST /api/filter                         Kalman hedge on series you send (no local data needed)
    GET  /api/synthetic                      a synthetic pair with known truth and every model's estimates
    GET  /                                   the research terminal (web/)
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..data.synthetic import SCENARIOS, make_pair
from ..research.case_studies import clean
from ..signals.hedges import build_model
from ..ssm.fast import dynreg_filter, first_finite
from ..stats.ols import simple_ols
from ..version import MODEL_VERSIONS, __version__

ROOT = pathlib.Path(__file__).resolve().parents[3]
CASES = ROOT / "results" / "cases"
EXPORTS = ROOT / "exports"
WEB = ROOT / "web"

app = FastAPI(title="Kalman Pairs Trading Lab", version=__version__,
              description="State-space hedge ratios, structural breaks and backtests (see docs/API.md)")


def _read(fn: pathlib.Path):
    if not fn.exists():
        raise HTTPException(404, f"{fn.name} not found (run the pipeline first)")
    return json.loads(fn.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    return {"status": "ok", "package_version": __version__, "model_versions": MODEL_VERSIONS,
            "cases_available": len(list(CASES.glob("*.json"))) if CASES.exists() else 0,
            "experiments_available": (EXPORTS / "index.json").exists()}


@app.get("/api/project")
def project():
    return _read(ROOT / "project.json")


@app.get("/api/experiments")
def experiments():
    return _read(EXPORTS / "index.json")


@app.get("/api/experiments/{experiment_id}")
def experiment(experiment_id: str):
    if not experiment_id.startswith("kpt-") or "/" in experiment_id or ".." in experiment_id:
        raise HTTPException(400, "bad experiment id")
    return _read(EXPORTS / f"{experiment_id}.json")


@app.get("/api/pairs")
def pairs():
    out = []
    for fn in sorted(CASES.glob("*.json")) if CASES.exists() else []:
        r = json.loads(fn.read_text(encoding="utf-8"))
        if r.get("kind") == "basket":           # one target against several peers: analysed, not traded
            out.append({"id": r["id"], "kind": "basket", "group": r["group"], "y": r["y"], "x": r["peers"],
                        "start": r["start"], "end": r["end"], "eg_pvalue_median": r["eg"]["median_p_basket"],
                        "net_sharpe": {}})
            continue
        wf = r.get("walk_forward", {}).get("families", {})
        out.append({"id": r["id"], "group": r["group"], "y": r["y"], "x": r["x"], "start": r["start"],
                    "end": r["end"], "eg_pvalue_last2y": r["eg_last2y"]["pvalue"],
                    "net_sharpe": {f: v["net"].get("sharpe") for f, v in wf.items()}})
    return {"pairs": out}


def _case_file(y: str, x: str) -> pathlib.Path:
    if not (y.isalnum() and x.isalnum()):
        raise HTTPException(400, "tickers must be alphanumeric")
    return CASES / f"{y.upper()}_{x.upper()}.json"


@app.get("/api/pairs/{y}/{x}")
def pair(y: str, x: str):
    return _read(_case_file(y, x))


@app.get("/api/pairs/{y}/{x}/kalman")
def pair_kalman(y: str, x: str, delta: float = Query(1e-4, gt=0, lt=1), rmult: float = Query(1.0, gt=0, le=100),
                days: int = Query(756, ge=50, le=6000), n_form: int = Query(504, ge=100, le=2000)):
    from ..research.case_studies import load_wide, pair_market
    try:
        mk, idx = pair_market(load_wide(), [y.upper(), x.upper()])
    except KeyError:
        raise HTTPException(404, "pair not in the local price cache")
    ly, lx = np.log(mk.close[:, 0]), np.log(mk.close[:, 1])
    return _kalman_payload(ly, lx, [str(d)[:10] for d in mk.dates], delta, rmult, days, n_form)


class FilterRequest(BaseModel):
    y: list[float] = Field(..., description="log prices of the dependent leg")
    x: list[float] = Field(..., description="log prices of the hedge leg")
    dates: list[str] | None = None
    delta: float = Field(1e-4, gt=0, lt=1, description="process noise / measurement noise (signal-to-noise ratio)")
    rmult: float = Field(1.0, gt=0, description="measurement noise = rmult x formation OLS residual variance")
    n_form: int = Field(252, ge=30, description="observations used to estimate the measurement noise")


@app.post("/api/filter")
def filter_series(req: FilterRequest):
    if len(req.y) != len(req.x) or len(req.y) < req.n_form + 2:
        raise HTTPException(400, "y and x must have equal length > n_form + 1")
    ly, lx = np.asarray(req.y, float), np.asarray(req.x, float)
    dates = req.dates or [str(i) for i in range(len(ly))]
    return _kalman_payload(ly, lx, dates, req.delta, req.rmult, len(ly) - req.n_form, req.n_form)


def _kalman_payload(ly, lx, dates, delta, rmult, days, n_form):
    n = len(ly)
    s0 = max(0, n - days - n_form)
    yy, xx = ly[s0:], lx[s0:]
    _, _, sd, _ = simple_ols(yy[:n_form], xx[:n_form])
    h0 = sd * sd
    c = first_finite(xx)
    f = dynreg_filter(yy, xx - c, delta * h0, delta * h0, rmult * h0, a0=yy[0], b0=1.0, burn=2)
    sl = slice(n_form, None)
    return clean({"dates": dates[s0:][n_form:], "delta": delta, "rmult": rmult, "h_hat": h0,
                  "beta": f.beta_filt[sl], "beta_sd": np.sqrt(f.P_filt[sl, 2]), "alpha": f.alpha_filt[sl] - f.beta_filt[sl] * c,
                  "innovation": f.v[sl], "innovation_sd": np.sqrt(f.F[sl]), "z": (f.v / np.sqrt(f.F))[sl],
                  "kalman_gain_beta": f.K[sl, 1], "loglik": float(np.sum(f.loglik_t[sl]))})


@app.get("/api/synthetic")
def synthetic(scenario: str = Query("rw_beta"), seed: int = Query(1, ge=0, le=10**6), n: int = Query(1000, ge=300, le=5000),
              n_form: int = Query(500, ge=100), models: str = Query("STATIC,ROLL120,KF-d0.001,KF-MLE")):
    if scenario not in SCENARIOS:
        raise HTTPException(400, f"scenario must be one of {SCENARIOS}")
    if n_form >= n - 50:
        raise HTTPException(400, "n_form must leave at least 50 trading days")
    sp = make_pair(scenario, n=n, seed=seed)
    out = {"scenario": scenario, "seed": seed, "true_beta": sp.beta, "true_spread": sp.spread,
           "break_index": sp.break_index, "n_form": n_form, "models": {}}
    for spec in models.split(","):
        try:
            sig = build_model(spec.strip()).compute(sp.y, sp.x, n_form)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        out["models"][spec] = {"beta": sig.beta, "z": sig.z, "beta_sd": sig.beta_sd}
    return clean(out)


if WEB.exists():
    app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")
