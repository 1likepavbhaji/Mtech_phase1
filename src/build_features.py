"""
Build the aligned, look-ahead-safe feature table.

    python -m src.build_features                 # uses data/raw
    python -m src.build_features --raw-dir data/raw_synth --out data/processed/features_synth.csv

Output columns
    <STK>_<feat>   9 technical features per stock
    m_*            macro / market features (lagged by publication delay)
    tgt_<STK>      next-day simple return  (TARGET, never an input)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def short(t):
    return t.replace(".NS", "")


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / (dn + 1e-12))


def stock_features(df):
    c, v = df["Close"], df["Volume"].replace(0, np.nan)
    r1 = c.pct_change()
    f = pd.DataFrame(index=df.index)
    f["ret1"] = r1
    f["ret5"] = c.pct_change(5)
    f["ret20"] = c.pct_change(20)
    f["vol20"] = r1.rolling(20).std()
    f["sma10"] = c / c.rolling(10).mean() - 1
    f["sma20"] = c / c.rolling(20).mean() - 1
    f["rsi14"] = rsi(c) / 100.0
    f["volchg"] = np.log(v / v.shift(1)).clip(-3, 3)
    f["volz"] = (v - v.rolling(20).mean()) / (v.rolling(20).std() + 1e-9)
    return f


def lag_series(s, n):
    return s.shift(n) if n else s


def build(raw_dir, out_path):
    raw_dir = Path(raw_dir)
    if not raw_dir.is_absolute():
        raw_dir = C.ROOT / raw_dir

    closes, parts = {}, []
    for t in C.STOCKS:
        p = raw_dir / f"prices_{t}.csv"
        df = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
        df = df[~df.index.duplicated()].dropna(subset=["Close"])
        closes[short(t)] = df
    idx = None
    for d in closes.values():
        idx = d.index if idx is None else idx.intersection(d.index)
    idx = idx.sort_values()

    for s, d in closes.items():
        d = d.loc[idx]
        f = stock_features(d)
        f.columns = [f"{s}_{c}" for c in f.columns]
        f[f"tgt_{s}"] = d["Close"].pct_change().shift(-1)
        parts.append(f)
    feat = pd.concat(parts, axis=1)

    # ---------------- macro ----------------
    m = pd.DataFrame(index=idx)
    mm = raw_dir / "macro_market.csv"
    if mm.exists():
        mk = pd.read_csv(mm, index_col=0, parse_dates=True).sort_index()
        mk = mk[~mk.index.duplicated()].reindex(idx).ffill()
        for name in mk.columns:
            mk[name] = lag_series(mk[name], C.MACRO_LAG_DAYS.get(name, 1))
        if "india_vix" in mk:
            m["m_india_vix"] = mk["india_vix"]
            m["m_india_vix_chg5"] = mk["india_vix"].pct_change(5)
        if "usdinr" in mk:
            m["m_usdinr_ret1"] = mk["usdinr"].pct_change()
            m["m_usdinr_ret5"] = mk["usdinr"].pct_change(5)
        if "brent" in mk:
            m["m_brent_ret5"] = mk["brent"].pct_change(5)
        if "us10y" in mk:
            m["m_us10y"] = mk["us10y"]
            m["m_us10y_chg5"] = mk["us10y"].diff(5)
        if "nifty" in mk:
            nr = mk["nifty"].pct_change()
            m["m_nifty_ret1"] = nr
            m["m_nifty_ret20"] = mk["nifty"].pct_change(20)
            m["m_nifty_vol20"] = nr.rolling(20).std()
            m["m_nifty_dd"] = mk["nifty"] / mk["nifty"].cummax() - 1
    else:
        print("[WARN] macro_market.csv missing")

    rp = raw_dir / "repo_rate.csv"
    if rp.exists():
        r = pd.read_csv(rp, parse_dates=["date"]).set_index("date")["repo"].sort_index()
        r = r.reindex(r.index.union(idx)).ffill().reindex(idx)
        m["m_repo"] = lag_series(r, C.MACRO_LAG_DAYS["repo"])

    rt = raw_dir / "india_rates.csv"
    have_daily_yield = False
    if rt.exists():
        rr = pd.read_csv(rt, index_col=0, parse_dates=True).sort_index()
        rr = rr[~rr.index.duplicated()].reindex(idx).ffill()
        for c in rr.columns:
            rr[c] = lag_series(rr[c], C.MACRO_LAG_DAYS.get(c, 1))
            m[f"m_{c}"] = rr[c]
        for c in ("y2", "y5", "y10"):
            if c in rr:
                m[f"m_{c}_chg5"] = rr[c].diff(5)
        if {"y2", "y5"} <= set(rr.columns):
            m["m_slope_5_2"] = rr["y5"] - rr["y2"]
        if {"y2", "y10"} <= set(rr.columns):
            m["m_slope_10_2"] = rr["y10"] - rr["y2"]
        if "y10" in rr and "m_repo" in m:
            m["m_y10_minus_repo"] = rr["y10"] - m["m_repo"]
        if {"aaa_5y", "y5"} <= set(rr.columns):
            m["m_credit_spread"] = rr["aaa_5y"] - rr["y5"]
        have_daily_yield = "y10" in rr.columns

    fr = raw_dir / "fred_india_10y_monthly.csv"
    if fr.exists() and not have_daily_yield:
        f = pd.read_csv(fr, parse_dates=["date"]).set_index("date")["fred_y10_monthly"].dropna()
        f.index = f.index + pd.Timedelta(days=C.FRED_MONTHLY_LAG_CALENDAR_DAYS)  # publication delay
        f = f.reindex(f.index.union(idx)).ffill().reindex(idx)
        m["m_y10_monthly_fallback"] = f
        if "m_repo" in m:
            m["m_y10_minus_repo"] = f - m["m_repo"]
        print("[INFO] Using monthly FRED 10Y fallback (no daily G-Sec file found).")

    feat = pd.concat([feat, m], axis=1)
    feat = feat.dropna(axis=1, how="all")
    macro_cols = [c for c in feat.columns if c.startswith("m_")]
    feat[macro_cols] = feat[macro_cols].ffill()
    feat = feat.replace([np.inf, -np.inf], np.nan)
    tgt_cols = [c for c in feat.columns if c.startswith("tgt_")]
    inp_cols = [c for c in feat.columns if c not in tgt_cols]
    feat = feat.dropna(subset=inp_cols)          # warm-up rows
    feat = feat.dropna(subset=tgt_cols)          # last row has no next-day target
    feat.index.name = "date"
    feat.to_csv(out_path)
    print(f"[OK] {out_path}: {feat.shape[0]} rows, {len(inp_cols)} inputs, {len(tgt_cols)} targets")
    print("     macro features:", [c for c in macro_cols])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(C.RAW))
    ap.add_argument("--out", default=str(C.PROC / "features.csv"))
    a = ap.parse_args()
    build(a.raw_dir, a.out)
