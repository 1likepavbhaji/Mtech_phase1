"""Central configuration. Edit here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
for _p in (RAW, PROC, OUT):
    _p.mkdir(parents=True, exist_ok=True)

START_DATE = "2018-01-01"
END_DATE = None  # None = up to today

# Top NIFTY 50 names by index weight (kept from your previous work).
STOCKS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS"]

# Market-based macro series available on Yahoo Finance.
MARKET_MACRO = {
    "india_vix": "^INDIAVIX",
    "nifty": "^NSEI",
    "usdinr": "INR=X",
    "brent": "BZ=F",
    "us10y": "^TNX",
}

# Publication lag (trading days) applied BEFORE a macro series is used.
# Conservative on purpose -> avoids look-ahead bias.
MACRO_LAG_DAYS = {
    "india_vix": 0,   # known at NSE close
    "nifty": 0,
    "usdinr": 1,
    "brent": 1,
    "us10y": 1,       # US market closes after India closes
    "y2": 1, "y5": 1, "y10": 1, "tb91": 1, "tb182": 1, "tb364": 1,
    "aaa_5y": 1,
    "repo": 0,        # effective on announcement date
}
FRED_MONTHLY_LAG_CALENDAR_DAYS = 45  # monthly OECD/FRED series: ~1.5 month publication delay

# RBI policy repo rate history (effective dates).  VERIFY against rbi.org.in before publishing!
REPO_HISTORY = [
    ("2018-01-01", 6.00), ("2018-06-06", 6.25), ("2018-08-01", 6.50),
    ("2019-02-07", 6.25), ("2019-04-04", 6.00), ("2019-06-06", 5.75),
    ("2019-08-07", 5.40), ("2019-10-04", 5.15), ("2020-03-27", 4.40),
    ("2020-05-22", 4.00), ("2022-05-04", 4.40), ("2022-06-08", 4.90),
    ("2022-08-05", 5.40), ("2022-09-30", 5.90), ("2022-12-07", 6.25),
    ("2023-02-08", 6.50), ("2025-02-07", 6.25), ("2025-04-09", 6.00),
    ("2025-06-06", 5.50), ("2025-12-05", 5.25),
]

SEED = 42
