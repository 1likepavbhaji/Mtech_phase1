"""
Weekly S&P 500 + US macro dataset for the replication of Liu et al. (2025), arXiv 2507.12835 (the base paper).

    python -m src.liu_data         -> data/processed/liu_sp500_weekly.csv
    python -m src.liu_data --end 2025-11-21 --out liu_sp500_weekly_ext.csv   (extended copy; the original is untouched)

Paper: weekly S&P 500, Jan 2022 - Apr 2024, with VIX, FEDFUNDS, DGS2, DGS10, BAMLH0A0HYM2 (HY spread);
z-score normalised; LSTM forecast of next week's S&P 500 move added to the state.
We download from 2010 so the LSTM (and the 'honest' agent protocol) has data BEFORE the paper's period.

Weekly bar = last trading day of the week (Friday close).  Daily FRED series are taken as of that day;
FEDFUNDS (monthly average, published early next month) is made available from the first day of the NEXT month.
Columns
    s_*   agent state (levels, z-scored by the trainer):  sp500, vix, fedfunds, dgs2, dgs10, credit
    x_*   LSTM inputs: sp500 weekly return (%), vix, fedfunds, dgs2, dgs10, credit
    raw_close   S&P 500 close (environment price)
    tgt_SP500   next week's return (target; never an input)
"""
import argparse
import io

import pandas as pd
import requests

from . import config as C

START, END = "2010-01-01", "2024-06-30"
# credit: the paper uses BAMLH0A0HYM2 (ICE BofA HY spread), but FRED now serves only its last 3 years (ICE licence)
# -> Moody's Baa - 10Y Treasury spread (BAA10Y), the standard long-history credit-risk substitute
FRED = {"dgs2": "DGS2", "dgs10": "DGS10", "credit": "BAA10Y", "fedfunds": "FEDFUNDS"}


def fred(sid):
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=30)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    return pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(d.iloc[:, 0])).dropna()


def main():
    import yfinance as yf
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default=END, help="last date to download (YYYY-MM-DD)")
    ap.add_argument("--out", default="liu_sp500_weekly.csv", help="file name in data/processed")
    a = ap.parse_args()
    end = a.end
    cols = {}
    for name, tk in (("sp500", "^GSPC"), ("vix", "^VIX")):
        d = yf.download(tk, start=START, end=end, auto_adjust=False, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        cols[name] = d["Close"].dropna()
        print(f"[OK] {tk}: {len(d)} days {d.index[0].date()} -> {d.index[-1].date()}")
    daily = pd.DataFrame(cols)
    for name, sid in FRED.items():
        s = fred(sid).loc["2009-06-01":end]
        if name == "fedfunds":
            s.index = s.index + pd.offsets.MonthBegin(1)          # monthly average known only next month
        daily[name] = s.reindex(s.index.union(daily.index)).ffill().reindex(daily.index)
        print(f"[OK] FRED {sid}: last {s.index[-1].date()}")
    daily = daily.dropna()
    daily.to_csv(C.RAW / a.out.replace("liu_sp500_weekly", "liu_daily"))
    w = daily.resample("W-FRI").last().dropna()
    w.index = daily["sp500"].resample("W-FRI").apply(lambda s: s.index[-1]).reindex(w.index).values  # real last day
    out = pd.DataFrame(index=pd.DatetimeIndex(w.index, name="date"))
    for k in ("sp500", "vix", "fedfunds", "dgs2", "dgs10", "credit"):
        out[f"s_{k}"] = w[k].values
    out["x_sp_ret"] = w["sp500"].pct_change().values * 100
    for k in ("vix", "fedfunds", "dgs2", "dgs10", "credit"):
        out[f"x_{k}"] = w[k].values
    out["raw_close"] = w["sp500"].values
    out["tgt_SP500"] = w["sp500"].pct_change().shift(-1).values
    out = out.dropna()
    out.to_csv(C.PROC / a.out)
    p = out.loc["2022-01-01":"2024-04-30"]
    print(f"[OK] {a.out}: {len(out)} weeks {out.index[0].date()} -> {out.index[-1].date()} | "
          f"paper period: {len(p)} weeks {p.index[0].date()} -> {p.index[-1].date()}, "
          f"S&P {p.raw_close.iloc[0]:.0f} -> {p.raw_close.iloc[-1]:.0f} ({p.raw_close.iloc[-1] / p.raw_close.iloc[0] - 1:+.1%})")


if __name__ == "__main__":
    main()
