"""Daily bars from Yahoo Finance's public chart endpoint (case-study pairs and the web demo).

Licence / use: Yahoo data are for personal research. Raw files stay in data/raw (git-ignored); only derived
analytics (hedge ratios, z-scores, backtest results) are published. Requests are cached and rate-limited.

Adjustments: ``adjclose`` is split- and dividend-adjusted. The adjusted open is open * adjclose / close (the same-day
ratio removes the split/dividend factor without mixing days). Yahoo leaves the newest session's adjclose empty after
the close; it is filled with the close (no corporate action assumed on that day; flagged in the frame).

Yahoo's ``close`` (and ``volume``) are split-adjusted too, so ``close`` is NOT the price that traded before a later
split. ``rawclose`` undoes the split events listed in the same file: raw_t = close_t * prod(numerator / denominator)
over the splits dated after t. Per-share costs need ``rawclose``; dollar volume is close * volume (both adjusted, so
the factors cancel).
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import time

import numpy as np
import pandas as pd

from .provenance import Manifest, sha256_bytes, utc_now

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{t}"
UA = "Mozilla/5.0 (compatible; research-script)"


def download(tickers, raw_dir, start: str = "2005-01-01", end: str | None = None, pause: float = 1.0,
             force: bool = False) -> Manifest:
    import requests

    raw_dir = pathlib.Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    man = Manifest(raw_dir / "manifest.json")
    p1 = int(dt.datetime.fromisoformat(start).replace(tzinfo=dt.timezone.utc).timestamp())
    p2 = int((dt.datetime.fromisoformat(end) if end else dt.datetime.now()).replace(tzinfo=dt.timezone.utc).timestamp()) + 86400
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    for tk in tickers:
        fn = raw_dir / f"{tk}.json"
        if fn.exists() and not force:
            continue
        params = {"period1": p1, "period2": p2, "interval": "1d", "events": "div,splits", "includeAdjustedClose": "true"}
        for attempt in range(4):
            r = sess.get(URL.format(t=tk), params=params, timeout=30)
            if r.status_code == 200:
                break
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        b = r.content
        fn.write_bytes(b)
        man.add(fn.name, source="Yahoo Finance chart API v8 (query1.finance.yahoo.com)", url=URL.format(t=tk),
                params={k: v for k, v in params.items()}, retrieved_at=utc_now(), sha256=sha256_bytes(b),
                bytes=len(b), licence="personal research use; raw data not redistributed")
        man.save()
        time.sleep(pause)
    return man


def parse(path) -> pd.DataFrame:
    js = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    res = js["chart"]["result"][0]
    ts = np.asarray(res.get("timestamp", []), dtype="int64")
    off = int(res["meta"].get("gmtoffset", 0))
    dates = pd.to_datetime(ts + off, unit="s").normalize()
    q = res["indicators"]["quote"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", [None] * len(ts))
    df = pd.DataFrame({"date": dates, "open": q.get("open"), "high": q.get("high"), "low": q.get("low"),
                       "close": q.get("close"), "volume": q.get("volume"), "adjclose": adj}).astype(
        {"open": float, "high": float, "low": float, "close": float, "volume": float, "adjclose": float})
    df = df.dropna(subset=["close"]).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    # drop a session that had not closed when the file was fetched (the chart API serves a live bar intraday)
    end = res["meta"].get("currentTradingPeriod", {}).get("regular", {}).get("end")
    fetched = res["meta"].get("regularMarketTime")
    if end and fetched and len(df) and fetched < end:
        last = pd.to_datetime(int(end) + off, unit="s").normalize()
        df = df[df["date"] < last].reset_index(drop=True)
    df["adjclose_filled"] = df["adjclose"].isna()
    df["adjclose"] = df["adjclose"].fillna(df["close"])
    df["adjopen"] = df["open"] * df["adjclose"] / df["close"]
    df["rawclose"] = df["close"] * split_factor(df["date"], split_events(res))
    df["ticker"] = res["meta"].get("symbol", pathlib.Path(path).stem)
    return df


def split_events(res: dict) -> list[tuple[pd.Timestamp, float]]:
    """(ex-date, numerator/denominator) for each split in a chart result; dates on the exchange's calendar."""
    off = int(res["meta"].get("gmtoffset", 0))
    out = []
    for s in (res.get("events") or {}).get("splits", {}).values():
        d = pd.to_datetime(int(s["date"]) + off, unit="s").normalize()
        out.append((d, float(s["numerator"]) / float(s["denominator"])))
    return sorted(out)


def split_factor(dates, events) -> np.ndarray:
    """Multiplier from split-adjusted to traded prices: the product of the ratios of the splits after each date."""
    d = pd.DatetimeIndex(dates).to_numpy()
    f = np.ones(len(d))
    for ex, ratio in events:
        f[d < np.datetime64(ex)] *= ratio
    return f


def load_panel(raw_dir, tickers=None) -> pd.DataFrame:
    """Long frame (date, ticker, open, high, low, close, adjclose, adjopen, volume) for the cached tickers."""
    raw_dir = pathlib.Path(raw_dir)
    files = sorted(raw_dir.glob("*.json"))
    frames = [parse(f) for f in files if f.name != "manifest.json" and (tickers is None or f.stem in tickers)]
    return pd.concat(frames, ignore_index=True)


def wide(panel: pd.DataFrame, field: str) -> pd.DataFrame:
    return panel.pivot(index="date", columns="ticker", values=field).sort_index()
