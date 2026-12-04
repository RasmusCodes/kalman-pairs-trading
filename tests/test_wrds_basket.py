"""WRDS panel builder (no connection needed: synthetic raw tables) and the multivariate basket models."""
import numpy as np
import pandas as pd

from kpt.data import ff48, wrds
from kpt.research.basket import fit_common_trend, kalman_basket
from kpt.ssm import common_trend

SIC = """ 1 Agric  Agriculture
          0100-0199 Agricultural production - crops

35 Comps  Computers
          3570-3579 Computer & office equipment

36 Chips  Electronic Equipment
          3674-3674 Semiconductors & related devices

48 Other  Almost Nothing
          4950-4959 Sanitary services
"""


def test_yahoo_rawclose_undoes_splits(tmp_path):
    """Yahoo's close is split-adjusted; rawclose must give back the traded price (here a 2:1 then a 1:2 reverse)."""
    import json
    from kpt.data import yahoo

    days = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"])
    off = -18000
    ts = [int((d + pd.Timedelta(hours=14, minutes=30)).timestamp()) - off for d in days]   # 14:30 exchange time
    traded = np.array([100.0, 102.0, 51.0, 50.0, 100.0])          # 2:1 split on Jan 6, 1:2 reverse on Jan 8
    adj = traded / np.array([2.0 * 0.5, 2.0 * 0.5, 0.5, 0.5, 1.0])  # Yahoo divides by the later ratios
    ev = {"a": {"date": int((days[2] + pd.Timedelta(hours=9, minutes=30)).timestamp()) - off, "numerator": 2,
                "denominator": 1}, "b": {"date": int((days[4] + pd.Timedelta(hours=9, minutes=30)).timestamp()) - off,
                                         "numerator": 1, "denominator": 2}}
    res = {"meta": {"gmtoffset": off, "symbol": "TEST"}, "timestamp": ts, "events": {"splits": ev},
           "indicators": {"quote": [{"open": adj.tolist(), "high": adj.tolist(), "low": adj.tolist(),
                                     "close": adj.tolist(), "volume": [1e6] * 5}],
                          "adjclose": [{"adjclose": adj.tolist()}]}}
    f = tmp_path / "TEST.json"
    f.write_text(json.dumps({"chart": {"result": [res]}}), encoding="utf-8")
    df = yahoo.parse(f)
    assert list(df["date"]) == list(days)
    np.testing.assert_allclose(df["rawclose"].to_numpy(), traded)
    np.testing.assert_allclose(df["close"].to_numpy(), adj)


def test_ff48_parse_and_map(tmp_path):
    f = tmp_path / "Siccodes48.txt"
    f.write_text(SIC, encoding="latin-1")
    d = ff48.load_definitions(f)
    assert set(d["ind_num"]) == {1, 35, 36, 48}
    out = ff48.map_sic([3571, 3674, 9999, 0, np.nan], d)
    assert out[0] == 35 and out[1] == 36 and out[2] == 48 and np.isnan(out[3]) and np.isnan(out[4])


def _raw(tmp_path):
    days = pd.bdate_range("2020-01-27", "2020-02-07")
    rows = []
    for i, d in enumerate(days):
        # A: 2-for-1 split on 2020-02-03 (raw price halves, CFACPR 2 -> 1); B: last trade 2020-02-04, then delisted
        a_px = 100.0 + i if d < pd.Timestamp("2020-02-03") else (100.0 + i) / 2
        rows.append({"permno": 1, "date": d, "prc": a_px, "ret": 0.01, "vol": 1000.0, "shrout": 500.0, "openprc": a_px,
                     "bid": a_px - 0.05, "ask": a_px + 0.05, "cfacpr": 2.0 if d < pd.Timestamp("2020-02-03") else 1.0,
                     "cfacshr": 2.0 if d < pd.Timestamp("2020-02-03") else 1.0})
        if d <= pd.Timestamp("2020-02-04"):
            rows.append({"permno": 2, "date": d, "prc": -20.0, "ret": -99.0 if i == 2 else 0.002, "vol": 50.0,
                         "shrout": 100.0, "openprc": 20.0, "bid": 19.9, "ask": 20.1, "cfacpr": 1.0, "cfacshr": 1.0})
    pd.DataFrame(rows).to_parquet(tmp_path / "dsf_2020.parquet", index=False)
    pd.DataFrame({"permno": [1, 2], "start": pd.to_datetime(["2000-01-01", "2020-01-29"]),
                  "ending": pd.to_datetime(["2024-12-31", "2020-02-04"])}).to_parquet(tmp_path / "dsp500list.parquet", index=False)
    pd.DataFrame({"permno": [1, 2], "permco": [11, 22], "namedt": pd.to_datetime(["1990-01-01", "1990-01-01"]),
                  "nameendt": pd.to_datetime(["2024-12-31", "2020-02-04"]), "shrcd": [11, 11], "exchcd": [3, 1],
                  "siccd": [3571, 3674], "ticker": ["AAA", "BBB"], "comnam": ["A INC", "B INC"]}).to_parquet(
        tmp_path / "dsenames.parquet", index=False)
    pd.DataFrame({"permno": [1, 2], "dlstdt": pd.to_datetime(["2024-12-31", "2020-02-04"]), "dlret": [np.nan, 0.05],
                  "dlstcd": [100, 233]}).to_parquet(tmp_path / "dsedelist.parquet", index=False)
    (tmp_path / "sic.txt").write_text(SIC, encoding="latin-1")
    return days


def test_build_panels_rules(tmp_path):
    days = _raw(tmp_path)
    out = tmp_path / "panels"
    wrds.build_panels(tmp_path, out, siccodes=tmp_path / "sic.txt", log=lambda s: None)
    prc = pd.read_parquet(out / "panel_prc.parquet")
    close = pd.read_parquet(out / "panel_close.parquet")
    tr = pd.read_parquet(out / "panel_tr.parquet")
    member = pd.read_parquet(out / "panel_member.parquet")
    d_before, d_after = pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-03")
    assert prc.loc[d_before, "1"] == 104.0 and prc.loc[d_after, "1"] == 52.5          # raw prices
    assert close.loc[d_before, "1"] == 52.0 and close.loc[d_after, "1"] == 52.5       # split-adjusted, continuous
    assert prc.loc[d_before, "2"] == 20.0                                             # |PRC| (CRSP's negative = midpoint)
    assert np.isnan(tr.loc[days[2], "2"])                                             # CRSP code -99 -> missing
    book = pd.Timestamp("2020-02-05")                                                 # first day after the last trade
    assert abs(tr.loc[book, "2"] - 0.05) < 1e-12                                      # daily delisting return booked
    assert not member.loc[pd.Timestamp("2020-01-28"), "2"] and member.loc[pd.Timestamp("2020-01-29"), "2"]
    m = pd.read_parquet(out / "monthly.parquet")
    assert set(m.loc[m.permno == 1, "ff48"]) == {35}
    b = m[m.permno == 2].set_index("date")["ff48"]
    # January: inside the name spell -> Chips (36); February month-end falls after the last name record
    # (delisted 4 Feb) -> no point-in-time industry, as in CRSP's monthly file
    assert b.loc[pd.Timestamp("2020-01-31")] == 36 and np.isnan(b.loc[pd.Timestamp("2020-02-07")])


def test_kalman_basket_recovers_weights():
    rng = np.random.default_rng(3)
    n, w = 1500, np.array([0.3, 0.5, -0.2, 0.4])
    X = np.cumsum(rng.normal(0, 0.015, (n, 4)), axis=0) + 4.0
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = 0.9 * s[t - 1] + rng.normal(0, 0.004)
    y = 0.2 + X @ w + s
    kb = kalman_basket(y, X, 500, delta=1e-4)
    assert np.max(np.abs(kb["w"][-1] - w)) < 0.12


def test_common_trend_mle_recovers_loadings():
    mod = common_trend(3, loadings=[1.0, 0.7, 1.3], mu=[0.0, 0.0, 0.0], phi=[0.95, 0.9, 0.97], q_trend=2e-4,
                       q_idio=[3e-5, 4e-5, 2e-5], h=1e-8, P_trend0=1e-2)
    Y, _ = mod.simulate(1200, rng=5, a1_draw=False)
    res, _, _ = fit_common_trend(Y + 4.0, maxiter=200)
    lam = res.params[:2]
    assert abs(lam[0] - 0.7) < 0.15 and abs(lam[1] - 1.3) < 0.2
