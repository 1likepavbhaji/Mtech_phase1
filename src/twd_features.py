"""
USD/TWD data + features for an exact replication of Chen et al. (2025), arXiv 2509.09176.

    python -m src.twd_features            # downloads and writes both versions below

Paper setup: daily USD/TWD 2000-01-01 -> 2025-04-30; train 2000-01-01 -> 2020-03-31, test 2020-04-01 -> 2025-04-30;
QLSTM inputs = open, high, low, close, MA5, MA10 (min-max scaled; our forecaster z-scores on the training period,
which is the same information up to an affine map); label = +-1.2 % move within 5 days.

Two price sources (the paper does not say which it used):
    data/processed/fx_twd_yahoo.csv   Yahoo TWD=X, full OHLC -> all 6 paper inputs, but history starts 2004-03 and
                                      Yahoo FX bars can contain look-ahead (Close == Open quirk; see the check)
    data/processed/fx_twd_fred.csv    FRED DEXTAUS (Fed noon NY rate), 2000 ->, clean, close only -> close, MA5, MA10
    data/processed/fx_twd_inv.csv     only if you put an Investing.com "USD TWD Historical Data" export at
                                      data/raw/USD_TWD.csv (OHLC from 2000, end of day)
Columns: px_* (raw price levels, as in the paper), ag_* (agent state, Table I), raw_close, tgt_USDTWD (next-day return)
"""
import io

import numpy as np
import pandas as pd
import requests

from . import config as C
from .fx_features import clean, read_fx

START, END = "2000-01-01", "2025-04-30"


def download():
    import yfinance as yf
    d = yf.download("TWD=X", start="1999-06-01", end="2025-05-01", auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close"]].dropna()
    d.index.name = "date"
    d.to_csv(C.RAW / "fx_USDTWD_yahoo.csv")
    print(f"[OK] Yahoo TWD=X: {len(d)} rows {d.index[0].date()} -> {d.index[-1].date()}")
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXTAUS", timeout=30)
    r.raise_for_status()
    f = pd.read_csv(io.StringIO(r.text))
    f.columns = ["date", "Close"]
    f["date"] = pd.to_datetime(f["date"])
    f["Close"] = pd.to_numeric(f["Close"], errors="coerce")
    f = f.dropna().set_index("date").loc["1999-06-01":"2025-04-30"]
    f.to_csv(C.RAW / "fx_USDTWD_fred.csv")
    print(f"[OK] FRED DEXTAUS: {len(f)} rows {f.index[0].date()} -> {f.index[-1].date()}")


def build(fx, out_path, src):
    fx = fx[(fx["Close"] > 0)]
    fx = clean(fx, "USDTWD")
    c = fx["Close"]
    ma5, ma10, ma20, ma60 = (c.rolling(n).mean() for n in (5, 10, 20, 60))
    out = pd.DataFrame(index=fx.index)
    if "Open" in fx.columns:
        out["px_open"], out["px_high"], out["px_low"] = fx["Open"], fx["High"], fx["Low"]
    out["px_close"], out["px_ma5"], out["px_ma10"] = c, ma5, ma10
    out["ag_price_ma20"] = c / ma20 - 1
    out["ag_price_ma60"] = c / ma60 - 1
    out["ag_ma5_ma20"] = (ma5 - ma20) / c
    out["ag_relvol20"] = c.rolling(20).std() / ma20
    out["raw_close"] = c
    out["tgt_USDTWD"] = c.pct_change().shift(-1)
    out = out.dropna().loc[START:END]
    out.index.name = "date"
    # look-ahead check: real FX daily returns have ~0 autocorrelation; same-day bar shape should not predict 5 days out
    r = c.pct_change().reindex(out.index)
    f5 = np.log(c).diff(5).shift(-5).reindex(out.index)
    msg = f"lag-1 autocorr of daily returns {r.autocorr(1):+.3f}"
    if "Open" in fx.columns:
        same = (fx["Open"] == fx["Close"]).reindex(out.index).mean()
        ics = {k: ((out[k] / out["px_close"]) - 1).corr(f5, method="spearman") for k in ("px_open", "px_high", "px_low")}
        msg += f"; Close==Open on {same:.0%} of days; IC vs next 5d: " + ", ".join(f"{k}={v:+.3f}" for k, v in ics.items())
    out.to_csv(out_path)
    print(f"[OK] {out_path.name} ({src}): {len(out)} rows {out.index[0].date()} -> {out.index[-1].date()}, "
          f"px inputs={sum(k.startswith('px_') for k in out)} | {msg}")


def main():
    download()
    y = pd.read_csv(C.RAW / "fx_USDTWD_yahoo.csv", index_col=0, parse_dates=True)
    build(y, C.PROC / "fx_twd_yahoo.csv", "Yahoo OHLC")
    f = pd.read_csv(C.RAW / "fx_USDTWD_fred.csv", index_col=0, parse_dates=True)
    build(f, C.PROC / "fx_twd_fred.csv", "FRED close-only")
    inv = C.RAW / "USD_TWD.csv"
    if inv.exists():
        fx, src = read_fx(inv)
        build(fx, C.PROC / "fx_twd_inv.csv", src)


if __name__ == "__main__":
    main()
