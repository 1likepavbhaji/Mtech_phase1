"""
Import a daily Indian yield / rate series from a CSV export (RBI DBIE, FBIL, CCIL, Investing.com ...)
into data/raw/india_rates.csv (one column per tenor).

Examples
    python -m src.import_yields --tenor y10 --file India_10Y.csv
    python -m src.import_yields --tenor y2  --file India_2Y.csv
    python -m src.import_yields --tenor y5  --file India_5Y.csv
    python -m src.import_yields --tenor tb91 --file India_91D_TBill.csv
    python -m src.import_yields --tenor aaa_5y --file AAA_5Y_corporate.csv   # optional credit proxy

Valid tenors: y2 y5 y10 tb91 tb182 tb364 aaa_5y
The file needs a date column and a value column. Investing.com style ("Date","Price") is auto-detected;
otherwise pass --date-col / --value-col.
"""
import argparse

import pandas as pd

from . import config as C

VALID = ["y2", "y5", "y10", "tb91", "tb182", "tb364", "aaa_5y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenor", required=True, choices=VALID)
    ap.add_argument("--file", required=True)
    ap.add_argument("--date-col", default=None)
    ap.add_argument("--value-col", default=None)
    a = ap.parse_args()

    df = pd.read_csv(a.file)
    low = {c.lower().strip(): c for c in df.columns}
    dcol = a.date_col or low.get("date") or df.columns[0]
    vcol = a.value_col or low.get("price") or low.get("close") or low.get("yield") or df.columns[1]
    s = pd.Series(pd.to_numeric(df[vcol].astype(str).str.replace(",", ""), errors="coerce").values,
                  index=pd.to_datetime(df[dcol], errors="coerce", dayfirst=False), name=a.tenor)
    s = s[~s.index.isna()].sort_index()
    s = s[~s.index.duplicated(keep="last")].dropna()

    out = C.RAW / "india_rates.csv"
    if out.exists():
        cur = pd.read_csv(out, index_col=0, parse_dates=True)
        cur = cur.drop(columns=[a.tenor], errors="ignore").join(s, how="outer")
    else:
        cur = s.to_frame()
    cur.index.name = "date"
    cur.sort_index().to_csv(out)
    print(f"[OK] {a.tenor}: {len(s)} rows ({s.index.min().date()} -> {s.index.max().date()}) -> {out}")


if __name__ == "__main__":
    main()
