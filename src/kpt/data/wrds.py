"""Pull the CRSP inputs of the study from WRDS and build the daily panel layout that kpt.data.crsp reads.

Connection: WRDS PostgreSQL through libpq's password file (%APPDATA%\\postgresql\\pgpass.conf on Windows,
~/.pgpass elsewhere) or the WRDS_USERNAME environment variable; the password is never read or stored by this code
(libpq reads it). Queries run as COPY ... TO STDOUT (CSV), one file per table and per year of the daily file, with a
manifest (rows, query, UTC time, SHA-256).

Panels written to ``out_dir`` (index = trading date, columns = PERMNO as text):

    panel_prc     |PRC|, the RAW closing price (what an order is placed at; used for commissions and price filters)
    panel_close   |PRC| / CFACPR, split-adjusted close     panel_open / panel_bid / panel_ask: same adjustment
    panel_volume  VOL x CFACSHR (split-adjusted shares)    panel_mcap: |PRC| x SHROUT / 1000 ($ millions)
    panel_dvol    |PRC| x VOL, the traded dollar volume. panel_close x panel_volume is |PRC| x VOL x CFACSHR / CFACPR,
                  which differs from it wherever the two factors differ (spin-offs, rights issues)
    panel_tr      RET (CRSP codes below -100% -> missing) with each DAILY delisting return (crsp.dsedelist) booked on
                  the first trading day after the last trade, or on the delisting date if later (Shumway 1997 fill for
                  performance delistings without a return)
    panel_member  S&P 500 member that day (crsp.dsp500list spells)
    monthly.parquet  permno x month-end: point-in-time SIC -> FF48, permco, ticker, comnam, S&P 500 member

The price, quote, volume, size and membership panels reproduce the earlier pipeline's exactly; total returns differ
on delisting days, where that pipeline booked CRSP's monthly delisting return (docs/PREREGISTRATION.md, Amendment 2).
``verify`` checks a new pull against an existing panel directory cell by cell.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import time

import numpy as np
import pandas as pd

HOST, PORT, DB = "wrds-pgdata.wharton.upenn.edu", 9737, "wrds"
PERF_DELIST = {500} | set(range(520, 585))
DSF_COLS = "permno, date, prc, ret, vol, shrout, openprc, bid, ask, cfacpr, cfacshr"
TEXT = {"ticker": str, "comnam": str}


# ------------------------------------------------------------------------------------------------ connection
def pgpass_path() -> pathlib.Path:
    return (pathlib.Path(os.environ["APPDATA"]) / "postgresql" / "pgpass.conf" if os.name == "nt"
            else pathlib.Path.home() / ".pgpass")


def wrds_username() -> str | None:
    """WRDS_USERNAME, else the user field of the WRDS line in the libpq password file (only that field is used)."""
    if os.environ.get("WRDS_USERNAME"):
        return os.environ["WRDS_USERNAME"]
    p = pgpass_path()
    if not p.exists():
        return None
    prefix = f"{HOST}:{PORT}:{DB}:"
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.startswith(prefix):
            return ln[len(prefix):].split(":", 1)[0]
    return None


def connect():
    import psycopg2
    user = wrds_username()
    if not user:
        raise RuntimeError("no WRDS login: set WRDS_USERNAME and a libpq password file (see docs/DATA.md)")
    return psycopg2.connect(host=HOST, port=PORT, dbname=DB, user=user, sslmode="require", connect_timeout=90)


def copy_query(conn, sql: str, dates=()) -> pd.DataFrame:
    buf = io.BytesIO()
    with conn.cursor() as cur:
        cur.copy_expert(f"COPY ({sql}) TO STDOUT WITH (FORMAT csv, HEADER true)", buf)
    buf.seek(0)
    df = pd.read_csv(buf, dtype=TEXT, keep_default_na=False, na_values=[""], low_memory=False)
    for c in dates:
        df[c] = pd.to_datetime(df[c], format="%Y-%m-%d")
    return df


# ------------------------------------------------------------------------------------------------ pull
def queries(start: str, end: str, permnos=None) -> dict:
    who = ("(select distinct permno from crsp.dsp500list)" if not permnos
           else "(" + ", ".join(str(int(p)) for p in permnos) + ")")
    q = {"dsp500list": (f"select permno, start, ending from crsp.dsp500list where permno in {who}", ["start", "ending"]),
         "dsenames": (f"select permno, permco, namedt, nameendt, shrcd, exchcd, siccd, ticker, comnam from crsp.dsenames "
                      f"where permno in {who}", ["namedt", "nameendt"]),
         "dsedelist": (f"select permno, dlstdt, dlret, dlstcd from crsp.dsedelist where permno in {who}", ["dlstdt"])}
    for y in range(int(start[:4]), int(end[:4]) + 1):
        a = max(start, f"{y}-01-01")
        b = min(end, f"{y}-12-31")
        q[f"dsf_{y}"] = (f"select {DSF_COLS} from crsp.dsf where permno in {who} and date between '{a}' and '{b}'", ["date"])
    return q


def pull(out_dir, start: str, end: str, permnos=None, log=print, force: bool = False) -> dict:
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man_fn = out / "manifest.json"
    man = json.loads(man_fn.read_text(encoding="utf-8")) if man_fn.exists() else {}
    conn = connect()
    try:
        for name, (sql, dates) in queries(start, end, permnos).items():
            fn = out / f"{name}.parquet"
            if fn.exists() and not force:
                continue
            t0 = time.time()
            df = copy_query(conn, sql, dates)
            df.to_parquet(fn, index=False)
            man[name] = {"rows": int(len(df)), "query": " ".join(sql.split()), "seconds": round(time.time() - t0, 1),
                         "pulled_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                         "sha256": hashlib.sha256(fn.read_bytes()).hexdigest()}
            man_fn.write_text(json.dumps(man, indent=1), encoding="utf-8")
            log(f"{name}: {len(df):,} rows ({time.time() - t0:.1f}s)")
    finally:
        conn.close()
    return man


def check_queries(start: str = "2024-12-02", end: str = "2024-12-03", permnos=(14593,)) -> list[str]:
    """Run every query with LIMIT 0: a wrong table or column fails here before anything is downloaded."""
    conn = connect()
    ok = []
    try:
        for name, (sql, _) in queries(start, end, permnos).items():
            with conn.cursor() as cur:
                cur.execute(f"select * from ({sql}) q limit 0")
            ok.append(name)
    finally:
        conn.close()
    return ok


# ------------------------------------------------------------------------------------------------ build
def _raw(raw_dir, name) -> pd.DataFrame:
    return pd.read_parquet(pathlib.Path(raw_dir) / f"{name}.parquet")


def delisting_events(delist: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    ev = delist.dropna(subset=["dlstdt"]).copy()
    exch = names.sort_values("nameendt").groupby("permno")["exchcd"].last()
    code = ev["dlstcd"].fillna(0).astype(int)
    fill = ev["dlret"].isna() & code.isin(PERF_DELIST)
    ev["shumway"] = fill
    ev.loc[fill, "dlret"] = np.where(ev.loc[fill, "permno"].map(exch).eq(3).to_numpy(), -0.55, -0.30)
    return ev.dropna(subset=["dlret"]).reset_index(drop=True)


def booking_dates(keys: pd.DataFrame, ev: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """First trading day after the security's last row on or before the delisting date (never before dlstdt)."""
    k = keys[["permno", "date"]].rename(columns={"date": "row_date"}).astype({"permno": "int64"}).sort_values("row_date")
    e = ev.astype({"permno": "int64"}).sort_values("dlstdt")
    k["row_date"] = k["row_date"].astype("datetime64[ns]")
    e["dlstdt"] = e["dlstdt"].astype("datetime64[ns]")
    out = pd.merge_asof(e, k, left_on="dlstdt", right_on="row_date", by="permno", direction="backward")
    out["book_date"] = pd.NaT
    has = out["row_date"].notna().to_numpy()
    i = np.maximum(cal.searchsorted(pd.DatetimeIndex(out.loc[has, "row_date"]), side="right"),
                   cal.searchsorted(pd.DatetimeIndex(out.loc[has, "dlstdt"]), side="left"))
    book = np.full(int(has.sum()), np.datetime64("NaT", "ns"))
    book[i < len(cal)] = cal.to_numpy()[i[i < len(cal)]]
    out.loc[has, "book_date"] = book
    out["book_date"] = out["book_date"].astype("datetime64[ns]")
    return out


def build_panels(raw_dir, out_dir, siccodes=None, log=print, dsf_dir=None, permnos=None, start=None, end=None) -> dict:
    """``dsf_dir``: folder of yearly dsf_YYYY.parquet files if not ``raw_dir`` (e.g. an earlier pull of the same CRSP
    vintage); ``permnos`` / ``start`` / ``end`` restrict the build."""
    from .ff48 import load_definitions, map_sic

    raw_dir, out = pathlib.Path(raw_dir), pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(pathlib.Path(dsf_dir or raw_dir).glob("dsf_*.parquet"))
    if start or end:
        y0, y1 = int((start or "1900")[:4]), int((end or "2999")[:4])
        files = [f for f in files if y0 <= int(f.stem.split("_")[1]) <= y1]
    keep = set(int(x) for x in permnos) if permnos is not None else None

    def _load(f, cols=None):
        d = pd.read_parquet(f, columns=cols)
        if keep is not None:
            d = d[d["permno"].isin(keep)]
        if start:
            d = d[d["date"] >= pd.Timestamp(start)]
        if end:
            d = d[d["date"] <= pd.Timestamp(end)]
        return d
    if not files:
        raise FileNotFoundError(f"no dsf_*.parquet in {raw_dir}: run the pull first")
    names, sp, dl = _raw(raw_dir, "dsenames"), _raw(raw_dir, "dsp500list"), _raw(raw_dir, "dsedelist")
    keys = pd.concat([_load(f, ["permno", "date"]) for f in files], ignore_index=True)
    keys["date"] = keys["date"].astype("datetime64[ns]")
    cal = pd.DatetimeIndex(np.unique(keys["date"].to_numpy()), name="date")
    permnos = pd.Index(np.unique(keys["permno"].to_numpy()))
    sids = [str(p) for p in permnos]
    shape = (len(cal), len(permnos))
    arr = {k: np.full(shape, np.nan) for k in ("tr", "prc", "close", "open", "bid", "ask", "volume", "dvol", "mcap")}
    for f in files:
        d = _load(f, ["permno", "date", "prc", "ret", "vol", "shrout", "openprc", "bid", "ask", "cfacpr", "cfacshr"])
        i = cal.get_indexer(d["date"].astype("datetime64[ns]"))
        j = permnos.get_indexer(d["permno"])
        ok = (i >= 0) & (j >= 0)
        i, j = i[ok], j[ok]
        d = d[ok]
        px = d["prc"].abs()
        fac = d["cfacpr"]
        good = (px > 0) & (fac > 0)
        adj = lambda s: (s.abs() / fac).where((s.abs() > 0) & (fac > 0))  # noqa: E731
        arr["tr"][i, j] = d["ret"].astype(float).where(d["ret"] >= -1.0).to_numpy()
        arr["prc"][i, j] = px.where(px > 0).to_numpy()
        arr["close"][i, j] = (px / fac).where(good).to_numpy()
        arr["open"][i, j] = adj(d["openprc"]).to_numpy()
        arr["bid"][i, j] = adj(d["bid"]).to_numpy()
        arr["ask"][i, j] = adj(d["ask"]).to_numpy()
        arr["volume"][i, j] = (d["vol"] * d["cfacshr"]).where(d["vol"] >= 0).to_numpy()
        arr["dvol"][i, j] = (px * d["vol"]).where((px > 0) & (d["vol"] >= 0)).to_numpy()
        arr["mcap"][i, j] = (px * d["shrout"] / 1000.0).where(px > 0).to_numpy()
    ev = booking_dates(keys, delisting_events(dl, names), cal)
    hit = ev.dropna(subset=["book_date"])
    bi, bj = cal.get_indexer(hit["book_date"]), permnos.get_indexer(hit["permno"])
    okb = (bi >= 0) & (bj >= 0)
    tr = arr["tr"]
    tr[bi[okb], bj[okb]] = (1 + np.nan_to_num(tr[bi[okb], bj[okb]])) * (1 + hit["dlret"].to_numpy()[okb]) - 1
    member = np.zeros(shape, dtype=bool)
    jj = permnos.get_indexer(sp["permno"])
    for a, b, c in zip(cal.searchsorted(pd.DatetimeIndex(sp["start"]), side="left"),
                       cal.searchsorted(pd.DatetimeIndex(sp["ending"]), side="right"), jj):
        if c >= 0:
            member[a:b, c] = True
    for k, v in arr.items():
        pd.DataFrame(v.astype("float64" if k == "tr" else "float32"), index=cal, columns=sids).to_parquet(out / f"panel_{k}.parquet")
    pd.DataFrame(member, index=cal, columns=sids).to_parquet(out / "panel_member.parquet")
    # monthly: one row per permno and month-end trading day on which the security has a row that month
    ym = cal.to_period("M")
    month_end = pd.Series(cal, index=ym).groupby(level=0).max()
    k2 = keys.assign(ym=keys["date"].dt.to_period("M"))[["permno", "ym"]].drop_duplicates()
    k2["date"] = k2["ym"].map(month_end)
    n = names.sort_values("namedt")
    mm = pd.merge_asof(k2.sort_values("date").astype({"date": "datetime64[ns]"}),
                       n.astype({"namedt": "datetime64[ns]"})[["permno", "namedt", "nameendt", "permco", "siccd", "ticker", "comnam"]],
                       left_on="date", right_on="namedt", by="permno", direction="backward")
    inside = (mm["date"] <= mm["nameendt"]).to_numpy()
    for c in ("permco", "siccd", "ticker", "comnam"):
        mm[c] = mm[c].where(inside)
    defs = load_definitions(siccodes)
    mm["ff48"] = map_sic(mm["siccd"].where(mm["siccd"] > 0), defs)
    mi = cal.get_indexer(mm["date"])
    mj = permnos.get_indexer(mm["permno"])
    mm["member"] = member[mi, mj]
    mm[["permno", "date", "ff48", "member", "permco", "siccd", "ticker", "comnam"]].sort_values(["permno", "date"]).to_parquet(
        out / "monthly.parquet", index=False)
    diag = {"days": len(cal), "securities": len(permnos), "rows": int(len(keys)), "delist_events": int(len(ev)),
            "delist_booked": int(okb.sum()), "first": str(cal[0].date()), "last": str(cal[-1].date())}
    (out / "build_diagnostics.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
    log(f"panels: {diag}")
    return diag


def verify(new_dir, ref_dir, fields=("tr", "close", "open", "bid", "ask", "volume", "dvol", "mcap", "member")) -> dict:
    """Cell-by-cell comparison of a fresh build with an existing panel directory on their common dates x PERMNOs
    (a field whose file is missing in either directory is reported as skipped)."""
    new_dir, ref_dir = pathlib.Path(new_dir), pathlib.Path(ref_dir)
    rep = {}
    for f in fields:
        if not ((new_dir / f"panel_{f}.parquet").exists() and (ref_dir / f"panel_{f}.parquet").exists()):
            rep[f] = {"skipped": "file missing in one of the directories"}
            continue
        a = pd.read_parquet(new_dir / f"panel_{f}.parquet")
        b = pd.read_parquet(ref_dir / f"panel_{f}.parquet")
        rows = a.index.intersection(b.index)
        cols = a.columns.intersection(b.columns)
        x, y = a.loc[rows, cols].to_numpy(), b.loc[rows, cols].to_numpy()
        if f == "member":
            rep[f] = {"cells": int(x.size), "mismatches": int((x != y).sum())}
            continue
        x, y = x.astype(float), y.astype(float)
        both = np.isfinite(x) & np.isfinite(y)
        rep[f] = {"cells": int(x.size), "both_finite": int(both.sum()),
                  "nan_pattern_mismatches": int((np.isfinite(x) != np.isfinite(y)).sum()),
                  "max_rel_diff": float(np.max(np.abs(x[both] - y[both]) / np.maximum(1e-12, np.abs(y[both])))) if both.any() else 0.0}
    return rep
