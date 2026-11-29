"""Standardised exports for the wider research platform (JSON + CSV, plus quant-research-os run manifests).

Every exported experiment is one JSON envelope (schema ``kpt.experiment/1``, documented in docs/SCHEMAS.md):

    {
      "schema": "kpt.experiment/1", "project": "kalman-pairs-trading",
      "experiment_id": "kpt-<12 hex>",            # SHA-256 of the canonical configuration
      "name": "...", "kind": "backtest | synthetic | case_study | diagnostic",
      "evidence": "out-of-sample test | validation | development | synthetic | case study (in-sample selection)",
      "created_at": "UTC ISO-8601", "package_version": "...", "model_versions": {...},
      "data": {"source": ..., "dataset_digest": ..., "licence": ..., "period": [start, end]},
      "config": {...}, "metrics": {...}, "files": {"daily_csv": "...", "qros_manifest": "..."}
    }

Daily results are CSV with a fixed header: date,experiment_id,strategy,net_return,equity,gross_leverage,n_open.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

import numpy as np
import pandas as pd

from ..data.provenance import sha256_file, utc_now
from ..version import MODEL_VERSIONS, __version__
from .qros_emit import RunManifest, write_returns_csv

SCHEMA = "kpt.experiment/1"
PROJECT = "kalman-pairs-trading"


def canonical(o):
    if isinstance(o, dict):
        return {str(k): canonical(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
    if isinstance(o, (list, tuple)):
        return [canonical(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not math.isfinite(f) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def experiment_id(config: dict) -> str:
    blob = json.dumps(canonical(config), sort_keys=True, separators=(",", ":")).encode()
    return "kpt-" + hashlib.sha256(blob).hexdigest()[:12]


def write_experiment(out_dir, *, name: str, kind: str, evidence: str, config: dict, metrics: dict,
                     data: dict, daily: pd.DataFrame | None = None, strategy: str | None = None,
                     period: tuple[str, str] | None = None, extra: dict | None = None, qros: bool = True) -> dict:
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eid = experiment_id({"name": name, "kind": kind, "config": config, "model_versions": MODEL_VERSIONS})
    env = {"schema": SCHEMA, "project": PROJECT, "experiment_id": eid, "name": name, "kind": kind,
           "evidence": evidence, "created_at": utc_now(), "package_version": __version__,
           "model_versions": MODEL_VERSIONS, "data": data, "config": config,
           "metrics": {k: v for k, v in metrics.items() if not isinstance(v, (list,))}, "files": {}}
    if extra:
        env.update(extra)
    if daily is not None and len(daily):
        d = pd.DataFrame({"date": pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d"), "experiment_id": eid,
                          "strategy": strategy or name, "net_return": daily["ret"].astype(float),
                          "equity": daily["equity"].astype(float),
                          "gross_leverage": (daily["gross"] / daily["equity"]).astype(float),
                          "n_open": daily["n_open"].astype(int)})
        csv = out / f"{eid}_daily.csv"
        d.to_csv(csv, index=False, lineterminator="\n")
        env["files"]["daily_csv"] = csv.name
        env["files"]["daily_csv_sha256"] = sha256_file(csv)
        if qros:
            rets = out / f"{eid}_returns.csv"
            write_returns_csv(rets, d["date"].tolist(), d["net_return"].tolist())
            m = RunManifest(PROJECT, name, family=config.get("family"), params=canonical(config),
                            test=period, periods_per_year=252, tags=[kind, evidence],
                            notes=f"kpt experiment {eid}")
            m.add_data("prices", data.get("dataset", "unknown"), sha256=data.get("dataset_digest", "0" * 64),
                       source=data.get("source"), license=data.get("licence"), licensed=bool(data.get("licensed")))
            m.set_returns(rets)
            m.add_metrics(**{k: float(v) for k, v in metrics.items()
                             if isinstance(v, (int, float, np.floating)) and math.isfinite(float(v))})
            mf = out / f"{eid}_qros-run.json"
            m.write(mf)
            env["files"]["qros_manifest"] = mf.name
    fn = out / f"{eid}.json"
    fn.write_text(json.dumps(canonical(env), indent=1, allow_nan=False), encoding="utf-8")
    return env


def write_index(out_dir) -> pathlib.Path:
    """experiments/index.json: one line per exported experiment (what the platform reads first)."""
    out = pathlib.Path(out_dir)
    rows = []
    for fn in sorted(out.glob("kpt-*.json")):
        if fn.name.endswith("_qros-run.json"):
            continue
        e = json.loads(fn.read_text(encoding="utf-8"))
        rows.append({"experiment_id": e["experiment_id"], "name": e["name"], "kind": e["kind"],
                     "evidence": e["evidence"], "created_at": e["created_at"], "file": fn.name,
                     "sharpe": e["metrics"].get("sharpe"), "n_trades": e["metrics"].get("n_trades")})
    idx = out / "index.json"
    idx.write_text(json.dumps({"schema": "kpt.experiment-index/1", "project": PROJECT, "generated_at": utc_now(),
                               "experiments": rows}, indent=1), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False, lineterminator="\n")
    return idx
