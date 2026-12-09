"""
Feature table for the USD/INR experiment (replication of Chen et al. 2025 in the Indian setting).

    python -m src.fx_features            # needs data/processed/features.csv and a USD/INR price file, first found of:
        data/raw/USD_INR.csv          Investing.com "USD INR Historical Data" export (OHLC, end of day)
        data/raw/fx_USDINR_fred.csv   FRED DEXINUS, Federal Reserve noon-New-York rate (close only; DEFAULT, clean,
                                      downloaded automatically by src.download_data)
        data/raw/fx_USDINR.csv        Yahoo INR=X (last resort - NOT reliable, see leakage_check)

Rows = Indian trading days (dates of features.csv) on which a USD/INR quote exists.
Timing: the FRED rate is fixed at noon New York (~21:30 IST), after the Indian close, so same-day Indian macro
(India VIX, NIFTY) is known when the agent trades; US / Brent series are lagged one day in features.csv.
Column groups (prefix decides who may use a column):
    px_*   Chen et al.'s QLSTM inputs: open, high, low, close, MA5, MA10 - in STATIONARY form
           (relative to today's close; close enters as its 1-day return). Chen min-max scales raw prices,
           which breaks out of sample for a trending pair (USD/INR 64 -> 94); this keeps the same information.
           With a close-only source (FRED) open/high/low are unavailable -> 1-day return, 5-day return, MA5, MA10.
    m_*    macro inputs for the macro-augmented QLSTM (already lagged by publication delay in features.csv)
    ag_*   market part of Chen et al.'s agent state (Table I): price vs MA20 / MA60, MA5-MA20 gap, 20-day rel. vol
    raw_close  price used by the trading environment (not an input)
    tgt_USDINR next-day return (target; never an input)

Data cleaning (Yahoo FX quotes have glitches):
    * one-day spikes that reverse the next day (net 2-day move < 30 % of the spike) AND either lie outside the
      day's own High-Low range (>1 % move) or exceed 2 % both ways are replaced by the average of the
      neighbouring closes; every fix is printed
    * High / Low are widened to contain Open and Close
"""
import argparse

import numpy as np
import pandas as pd

from . import config as C

# USD/INR macro inputs (taken from features.csv, already lagged); more are added in add_usdinr_drivers():
# dollar index 5d/20d change, US 2Y 5d change, India-US 10Y gap 20d change (+ FII flows if a file is provided)
MACRO = ["m_india_vix", "m_india_vix_chg5", "m_brent_ret5", "m_nifty_ret20"]


def clean(df, name="USDINR"):
    df = df.copy()
    ohlc = {"Open", "High", "Low"} <= set(df.columns)
    c = df["Close"].values.copy()
    hi = df["High"].values if ohlc else None
    lo = df["Low"].values if ohlc else None
    fixes = []
    for t in range(1, len(c) - 1):
        r0, r1 = c[t] / c[t - 1] - 1, c[t + 1] / c[t] - 1
        reverses = np.sign(r0) != np.sign(r1) and abs((1 + r0) * (1 + r1) - 1) < 0.3 * abs(r0)
        outside = ohlc and (c[t] > hi[t] * 1.001 or c[t] < lo[t] * 0.999)   # close outside the day's own range
        if reverses and ((outside and abs(r0) > 0.01) or (abs(r0) > 0.02 and abs(r1) > 0.02)):
            new = 0.5 * (c[t - 1] + c[t + 1])
            fixes.append((df.index[t].date(), round(c[t], 3), round(new, 3)))
            c[t] = new
            if ohlc and abs(df["Open"].iloc[t] / new - 1) > 0.01:
                df.iloc[t, df.columns.get_loc("Open")] = new
    df["Close"] = c
    if ohlc:
        df["High"] = df[["High", "Open", "Close"]].max(axis=1)
        df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    for d, old, new in fixes:
        print(f"[clean] {name} {d}: spike close {old} -> {new}")
    return df


def _on_days(s, idx, lag=1):
    """align a series on another calendar to idx (forward-fill), then lag by `lag` rows of idx"""
    s = s.dropna()
    return s.reindex(s.index.union(idx)).ffill().reindex(idx).shift(lag)


def add_usdinr_drivers(out, feat, idx):
    """USD/INR-specific drivers. US / global series are lagged one Indian trading day (conservative).
    data/raw/fred_daily.csv (src.download_data): Fed broad dollar index, US 2Y / 10Y
    data/raw/fii_flows.csv (optional, manual): columns date, fii_net  (net FPI equity flow, Rs crore)"""
    p = C.RAW / "fred_daily.csv"
    if p.exists():
        f = pd.read_csv(p, index_col=0, parse_dates=True)
        if "usd_broad" in f:
            d = _on_days(f["usd_broad"], idx)
            out["m_usd_broad_ret5"] = d.pct_change(5) * 100
            out["m_usd_broad_ret20"] = d.pct_change(20) * 100
        if "us2y" in f:
            out["m_us2y_chg5"] = _on_days(f["us2y"], idx).diff(5)
        if "us10y" in f and "m_y10" in feat:
            gap = feat.loc[idx, "m_y10"] - _on_days(f["us10y"], idx)     # India 10Y - US 10Y
            out["m_india_us_10y_gap_chg20"] = gap.diff(20)
    else:
        print("[WARN] data/raw/fred_daily.csv missing - run python -m src.download_data (dollar index, US yields, CNY)")
    q = C.RAW / "fii_flows.csv"
    if q.exists():
        g = pd.read_csv(q, parse_dates=["date"]).set_index("date")["fii_net"].sort_index()
        g = g.reindex(g.index.union(idx)).fillna(0.0)                   # no report = no flow
        out["m_fii_net_5d"] = g.rolling(5).sum().reindex(idx).shift(1) / 1e4      # Rs 10k crore units, lag 1
        out["m_fii_net_20d"] = g.rolling(20).sum().reindex(idx).shift(1) / 1e4
        print("[info] FII flows included")


def read_fx(path):
    """Investing.com export ("Date","Price","Open","High","Low",...) or the Yahoo file from download_data."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    cols = {k.lower().strip(): k for k in raw.columns}
    if "price" in cols:                                          # Investing.com
        num = lambda s: pd.to_numeric(raw[cols[s]].astype(str).str.replace(",", ""), errors="coerce")
        fx = pd.DataFrame({"Open": num("open"), "High": num("high"), "Low": num("low"), "Close": num("price")})
        fx.index = pd.to_datetime(raw[cols["date"]], format="%m/%d/%Y", errors="coerce")
        src = "Investing.com"
    else:
        fx = pd.read_csv(path, index_col=0, parse_dates=True)
        if "Open" in fx.columns:
            fx, src = fx[["Open", "High", "Low", "Close"]], "Yahoo"
        else:
            fx, src = fx[["Close"]], "FRED DEXINUS (close only)"
    fx = fx[~fx.index.isna()].sort_index()
    return fx[~fx.index.duplicated(keep="last")].dropna(), src


def leakage_check(out):
    """Real FX daily returns have ~0 autocorrelation and no same-day bar feature predicts the future strongly."""
    from .common import forward_returns
    r = out["px_close_ret1"]
    f5 = pd.Series(forward_returns(out[["tgt_USDINR"]].values, 5)[:, 0], index=out.index)
    ac = r.autocorr(1)
    ics = {c: out[c].corr(f5, method="spearman") for c in ("px_open", "px_high", "px_low") if c in out}
    print(f"[check] lag-1 autocorrelation of daily returns = {ac:+.3f} (real FX ~ 0)"
          + ("; IC of bar features vs next 5d: " + ", ".join(f"{k}={v:+.3f}" for k, v in ics.items()) if ics else ""))
    if abs(ac) > 0.08 or max([abs(v) for v in ics.values()] or [0]) > 0.1:
        print("[WARN] the price file looks noisy / look-ahead contaminated (e.g. Yahoo INR=X, whose 'Close' is often "
              "the day's OPEN while High/Low cover the whole day). Results built on it are not trustworthy -> "
              "use an end-of-day source such as the Investing.com USD/INR historical-data export.")


def build(out_path, fx_file):
    fx, src = read_fx(fx_file)
    print(f"[info] USD/INR source: {src} ({fx_file}) {fx.index[0].date()} -> {fx.index[-1].date()}, {len(fx)} rows")
    feat = pd.read_csv(C.PROC / "features.csv", index_col=0, parse_dates=True)
    idx = feat.index.intersection(fx.index)
    fx = clean(fx.loc[idx])
    c = fx["Close"]
    ma5, ma10, ma20, ma60 = (c.rolling(n).mean() for n in (5, 10, 20, 60))

    out = pd.DataFrame(index=idx)
    if "Open" in fx.columns:
        out["px_open"] = (fx["Open"] / c - 1) * 100
        out["px_high"] = (fx["High"] / c - 1) * 100
        out["px_low"] = (fx["Low"] / c - 1) * 100
    else:
        out["px_ret5"] = c.pct_change(5) * 100
    out["px_close_ret1"] = c.pct_change() * 100
    out["px_ma5"] = (ma5 / c - 1) * 100
    out["px_ma10"] = (ma10 / c - 1) * 100
    for m in MACRO:
        if m in feat:
            out[m] = feat.loc[idx, m]
    add_usdinr_drivers(out, feat, idx)
    out["ag_price_ma20"] = c / ma20 - 1
    out["ag_price_ma60"] = c / ma60 - 1
    out["ag_ma5_ma20"] = (ma5 - ma20) / c
    out["ag_relvol20"] = c.rolling(20).std() / ma20
    out["raw_close"] = c
    out["tgt_USDINR"] = c.pct_change().shift(-1)
    out = out.replace([np.inf, -np.inf], np.nan)
    inputs = [k for k in out.columns if k != "tgt_USDINR"]
    out = out.dropna(subset=inputs).dropna(subset=["tgt_USDINR"])
    out.index.name = "date"
    leakage_check(out)
    out.to_csv(out_path)
    print(f"[OK] {out_path}: {len(out)} rows {out.index[0].date()} -> {out.index[-1].date()} | "
          f"px={sum(k.startswith('px_') for k in out)} m={sum(k.startswith('m_') for k in out)} "
          f"ag={sum(k.startswith('ag_') for k in out)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    cands = [C.RAW / "USD_INR.csv", C.RAW / "fx_USDINR_fred.csv", C.RAW / "fx_USDINR.csv"]
    ap.add_argument("--fx-file", default=str(next((p for p in cands if p.exists()), cands[1])))
    ap.add_argument("--out", default=str(C.PROC / "fx_features.csv"))
    a = ap.parse_args()
    build(a.out, a.fx_file)
