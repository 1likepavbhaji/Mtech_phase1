"""
Generate a SYNTHETIC dataset in the same format as download_data.py - ONLY to smoke-test the code
(no internet needed). Never report results from it.

    python -m src.make_synthetic            # writes data/raw_synth/
    python -m src.build_features --raw-dir data/raw_synth --out data/processed/features_synth.csv
"""
import numpy as np
import pandas as pd

from . import config as C


def main(n=900, seed=0):
    rng = np.random.default_rng(seed)
    out = C.ROOT / "data" / "raw_synth"
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.bdate_range("2021-01-01", periods=n)
    mkt = rng.normal(0.0004, 0.01, n)
    vix = 15 + np.cumsum(rng.normal(0, 0.4, n)); vix = np.clip(vix, 9, 45)
    for t in C.STOCKS:
        r = 0.7 * mkt + rng.normal(0.0002, 0.012, n) - 0.0002 * (vix - 15) / 10
        close = 1000 * np.exp(np.cumsum(r))
        df = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                           "Volume": rng.integers(1e6, 5e6, n)}, index=idx)
        df.index.name = "date"
        df.to_csv(out / f"prices_{t}.csv")
    nifty = 15000 * np.exp(np.cumsum(mkt))
    macro = pd.DataFrame({"india_vix": vix, "nifty": nifty,
                          "usdinr": 74 * np.exp(np.cumsum(rng.normal(0.0001, 0.002, n))),
                          "brent": 70 * np.exp(np.cumsum(rng.normal(0, 0.02, n))),
                          "us10y": 2 + np.cumsum(rng.normal(0, 0.03, n))}, index=idx)
    macro.index.name = "date"; macro.to_csv(out / "macro_market.csv")
    y10 = 6.5 + np.cumsum(rng.normal(0, 0.02, n))
    rates = pd.DataFrame({"y2": y10 - 0.6, "y5": y10 - 0.3, "y10": y10, "tb91": y10 - 1.0,
                          "aaa_5y": y10 + 0.5}, index=idx)
    rates.index.name = "date"; rates.to_csv(out / "india_rates.csv")
    pd.DataFrame(C.REPO_HISTORY, columns=["date", "repo"]).to_csv(out / "repo_rate.csv", index=False)
    print("[OK] synthetic data in", out)


if __name__ == "__main__":
    main()
