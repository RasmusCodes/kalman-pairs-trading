"""Standard exports, quant-research-os manifests, the HTTP API and the browser parity vectors."""
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from kpt.export import experiment_id, write_experiment, write_index

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_experiment_id_is_deterministic_and_order_free():
    assert experiment_id({"a": 1, "b": [1, 2]}) == experiment_id({"b": [1, 2], "a": 1})
    assert experiment_id({"a": 1}) != experiment_id({"a": 2})


def test_write_experiment_envelope_csv_and_qros(tmp_path):
    daily = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=30), "ret": np.linspace(-0.001, 0.001, 30),
                          "equity": np.linspace(1e7, 1.01e7, 30), "gross": 1e6, "n_open": 1})
    env = write_experiment(tmp_path, name="unit", kind="backtest", evidence="synthetic", config={"family": "x"},
                           metrics={"sharpe": 0.5, "nan_metric": float("nan")}, data={"dataset": "d", "dataset_digest": "0" * 64},
                           daily=daily, period=("2020-01-01", "2020-02-11"))
    j = json.loads((tmp_path / f"{env['experiment_id']}.json").read_text())
    assert j["schema"] == "kpt.experiment/1" and j["metrics"]["nan_metric"] is None
    csv = pd.read_csv(tmp_path / j["files"]["daily_csv"])
    assert list(csv.columns) == ["date", "experiment_id", "strategy", "net_return", "equity", "gross_leverage", "n_open"]
    q = json.loads((tmp_path / j["files"]["qros_manifest"]).read_text())
    assert q["schema"] == "qros.run-manifest/1" and q["results"]["returns"]["sha256"]
    idx = json.loads(write_index(tmp_path).read_text())
    assert idx["experiments"][0]["experiment_id"] == env["experiment_id"]


def test_api_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from kpt.api.app import app
    from kpt.ssm.fast import dynreg_filter, first_finite
    from kpt.stats.ols import simple_ols

    c = TestClient(app)
    assert c.get("/api/health").json()["status"] == "ok"
    s = c.get("/api/synthetic", params={"scenario": "break", "seed": 3, "n": 600, "n_form": 300}).json()
    assert len(s["true_beta"]) == 600 and "KF-d0.001" in s["models"]
    assert c.get("/api/synthetic", params={"scenario": "nope"}).status_code == 400
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 0.02, 400)) + 4
    y = 0.2 + 1.1 * x + rng.normal(0, 0.01, 400)
    r = c.post("/api/filter", json={"y": y.tolist(), "x": x.tolist(), "delta": 1e-3, "n_form": 200}).json()
    _, _, sd, _ = simple_ols(y[:200], x[:200])
    h = sd * sd
    f = dynreg_filter(y, x - first_finite(x), 1e-3 * h, 1e-3 * h, h, a0=y[0], b0=1.0, burn=2)
    assert np.allclose(r["beta"], f.beta_filt[200:], atol=1e-12)
    assert c.get("/api/experiments/kpt-doesnotexist").status_code == 404
    assert c.get("/api/experiments/..%2Fsecret").status_code in (400, 404)
    assert c.get("/api/pairs/AB$/CD").status_code in (400, 404)


def test_api_pairs_lists_pairs_and_baskets(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import kpt.api.app as api

    pair = {"id": "AAA/BBB", "group": "g", "y": "AAA", "x": "BBB", "start": "2020-01-02", "end": "2024-12-31",
            "eg_last2y": {"pvalue": 0.2}, "walk_forward": {"families": {"rolling": {"net": {"sharpe": 0.1}}}}}
    basket = {"id": "AAA/BASKET", "kind": "basket", "group": "g", "y": "AAA", "peers": ["BBB", "CCC"],
              "start": "2020-01-02", "end": "2024-12-31", "eg": {"median_p_basket": 0.3}}
    (tmp_path / "AAA_BBB.json").write_text(json.dumps(pair), encoding="utf-8")
    (tmp_path / "AAA_BASKET.json").write_text(json.dumps(basket), encoding="utf-8")
    monkeypatch.setattr(api, "CASES", tmp_path)
    c = TestClient(api.app)
    rows = {r["id"]: r for r in c.get("/api/pairs").json()["pairs"]}
    assert rows["AAA/BBB"]["net_sharpe"] == {"rolling": 0.1} and rows["AAA/BBB"]["eg_pvalue_last2y"] == 0.2
    assert rows["AAA/BASKET"]["kind"] == "basket" and rows["AAA/BASKET"]["x"] == ["BBB", "CCC"]
    assert c.get("/api/pairs/AAA/BASKET").json()["kind"] == "basket"


def _same(a, b, rtol=1e-9, atol=1e-12, path="$"):
    """Structural equality with a floating-point tolerance (last-digit differences across platforms are fine)."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _same(a[k], b[k], rtol, atol, f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, rtol, atol, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None, path
        assert abs(a - b) <= atol + rtol * max(abs(a), abs(b)), f"{path}: {a} vs {b}"
    else:
        assert a == b, path


def test_browser_parity_vectors_are_current(tmp_path):
    """web/test/parity.json must match what the Python engine produces today (the JS side is checked in CI).
    The file is regenerated into a temporary copy, so the repository is never modified by the test."""
    import shutil
    import subprocess
    import sys
    fn = ROOT / "web" / "test" / "parity.json"
    committed = json.loads(fn.read_text())
    work = tmp_path / "repo"
    (work / "web" / "test").mkdir(parents=True)
    shutil.copytree(ROOT / "scripts", work / "scripts")
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run([sys.executable, str(work / "scripts" / "make_parity.py")], check=True, capture_output=True, env=env)
    _same(json.loads((work / "web" / "test" / "parity.json").read_text()), committed)
