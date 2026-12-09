"""
Download raw data.  RUN THIS ON YOUR OWN MACHINE (needs internet).

    python -m src.download_data

Writes to data/raw/:
    prices_<TICKER>.csv         OHLCV for each stock          (Yahoo Finance)
    macro_market.csv            India VIX, Nifty, USDINR, Brent, US10Y (Yahoo Finance)
    repo_rate.csv               RBI repo rate history         (from config.REPO_HISTORY)
    fred_india_10y_monthly.csv  best-effort monthly 10Y yield (FRED/OECD) - fallback only

Indian G-Sec 2Y/5Y/10Y daily yields and corporate spreads are NOT freely
available through a stable API.  Get them from RBI DBIE / FBIL / CCIL (official) or an
Investing.com historical-data export and load them with:

    python -m src.import_yields --tenor y10 --file India_10Y_Bond_Yield.csv
"""
import io
import sys

import pandas as pd
import requests

from . import config as C


def download_stocks():
    import yfinance as yf
    for t in C.STOCKS:
        df = yf.download(t, start=C.START_DATE, end=C.END_DATE, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.empty:
            print(f"[WARN] no data for {t}")
            continue
        df.index.name = "date"
        df.to_csv(C.RAW / f"prices_{t}.csv")
        print(f"[OK] {t}: {len(df)} rows  {df.index.min().date()} -> {df.index.max().date()}")


def download_market_macro():
    import yfinance as yf
    cols = {}
    for name, tk in C.MARKET_MACRO.items():
        df = yf.download(tk, start=C.START_DATE, end=C.END_DATE, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.empty:
            print(f"[WARN] no data for {name} ({tk})")
            continue
        cols[name] = df["Close"]
        print(f"[OK] {name} ({tk}): {len(df)} rows")
    pd.DataFrame(cols).rename_axis("date").to_csv(C.RAW / "macro_market.csv")


def download_fx(ticker="INR=X", name="USDINR"):
    """Full OHLC of USD/INR for the FX experiment (Chen et al. style) -> data/raw/fx_USDINR.csv"""
    import yfinance as yf
    df = yf.download(ticker, start=C.START_DATE, end=C.END_DATE, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        print(f"[WARN] no data for {ticker}")
        return
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index.name = "date"
    df.to_csv(C.RAW / f"fx_{name}.csv")
    print(f"[OK] {name} OHLC ({ticker}): {len(df)} rows  {df.index.min().date()} -> {df.index.max().date()}")


def download_fx_fred():
    """Official daily USD/INR (Federal Reserve H.10, noon New York buying rate; FRED series DEXINUS).
    Close only, but clean and consistently timed -> preferred over Yahoo INR=X. -> data/raw/fx_USDINR_fred.csv"""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXINUS"
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ["date", "Close"]
        df["date"] = pd.to_datetime(df["date"])
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna().set_index("date").loc[C.START_DATE:]
        df.to_csv(C.RAW / "fx_USDINR_fred.csv")
        print(f"[OK] USD/INR FRED DEXINUS: {len(df)} rows {df.index.min().date()} -> {df.index.max().date()}")
    except Exception as e:
        print(f"[WARN] FRED USD/INR download failed ({e})")


FRED_DAILY = {"us2y": "DGS2", "us10y": "DGS10", "usd_broad": "DTWEXBGS", "usdcny": "DEXCHUS"}


def download_fred_daily():
    """Daily US / global drivers of USD/INR from FRED -> data/raw/fred_daily.csv
    us2y, us10y (Treasury yields), usd_broad (Fed broad trade-weighted dollar index), usdcny (yuan per USD)"""
    cols = {}
    for name, sid in FRED_DAILY.items():
        try:
            r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=30)
            r.raise_for_status()
            d = pd.read_csv(io.StringIO(r.text))
            s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(d.iloc[:, 0]))
            cols[name] = s.dropna().loc[C.START_DATE:]
            print(f"[OK] FRED {sid} ({name}): {len(cols[name])} rows -> {cols[name].index.max().date()}")
        except Exception as e:
            print(f"[WARN] FRED {sid} failed ({e})")
    if cols:
        pd.DataFrame(cols).rename_axis("date").to_csv(C.RAW / "fred_daily.csv")


def write_repo_rate():
    df = pd.DataFrame(C.REPO_HISTORY, columns=["date", "repo"])
    df.to_csv(C.RAW / "repo_rate.csv", index=False)
    print("[OK] repo_rate.csv (verify against rbi.org.in)")


def download_fred_monthly():
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=INDIRLTLT01STM"
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ["date", "fred_y10_monthly"]
        df["fred_y10_monthly"] = pd.to_numeric(df["fred_y10_monthly"], errors="coerce")
        df.to_csv(C.RAW / "fred_india_10y_monthly.csv", index=False)
        print(f"[OK] FRED India 10Y monthly: {len(df)} rows")
    except Exception as e:  # best effort only
        print(f"[WARN] FRED download failed ({e}). Skipping - provide daily yields instead.")


if __name__ == "__main__":
    download_stocks()
    download_market_macro()
    download_fx()
    download_fx_fred()
    download_fred_daily()
    write_repo_rate()
    download_fred_monthly()
    print("\nNext: (optional but recommended) import RBI/CCIL/Investing.com yields with src.import_yields,")
    print("then run:  python -m src.build_features")
    sys.exit(0)
