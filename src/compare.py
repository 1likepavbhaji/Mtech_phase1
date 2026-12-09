"""
Collect every result into one table.     python -m src.compare
-> outputs/summary_forecast_<target>.csv, outputs/summary_rl.csv (all metrics), outputs/summary_rl_significance.csv
Portfolio metrics are recomputed from each run's saved daily files, so older runs get every metric too.
Prints the results in the layout of Liu et al. Table II and Chen et al. Table IV.
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from .common import load_features
from .metrics import bench_returns, perf, significance


def main():
    # ---------- forecasting: one table per target type ----------
    NEXT_COLS = ["rmse", "zero_rmse", "mae", "directional_acc", "ic", "pred_std", "actual_std"]
    PAPER_COLS = ["accuracy", "majority_acc", "balanced_acc", "auc", "ic", "n_labelled", "pred_up_rate"]
    rows = {"next": [], "paper": []}
    for p in sorted((C.OUT / "forecast").glob("*/metrics.json")):
        m = json.load(open(p))
        kind = m.get("target", "next")
        cols = PAPER_COLS if kind == "paper" else NEXT_COLS
        rows[kind].append(dict(model=m["tag"], q_params=m["quantum_params"], c_params=m["classical_params"],
                               **{c: m["test"].get(c) for c in cols}))
    for kind, fname in (("next", "baselines.json"), ("paper", "baselines_paper.json")):
        bp = C.OUT / "forecast" / fname
        if bp.exists():
            cols = PAPER_COLS if kind == "paper" else NEXT_COLS
            for k, v in json.load(open(bp))["test"].items():
                rows[kind].append(dict(model="BL:" + k, **{c: v.get(c) for c in cols}))
    for kind, title in (("next", "next-day return"), ("paper", "paper target: +/-1.2% within 5 days")):
        f = pd.DataFrame(rows[kind])
        if len(f):
            f.to_csv(C.OUT / f"summary_forecast_{kind}.csv", index=False)
            print(f"\nFORECASTING - {title} (test set)\n", f.round(4).to_string(index=False))

    # ---------- portfolio agents ----------
    runs = sorted((C.OUT / "rl").glob("*/metrics.json"))
    if not runs:
        return
    full, sig_rows, bench_dates = {}, [], None
    for p in runs:
        name, met, r, m = run_metrics(p.parent)
        full[name] = dict(q_params=m["quantum_params"], c_params=m["classical_params"],
                          val_sharpe=m["val"]["sharpe"], **met)
        if bench_dates is None:
            bench_dates, bench_args = r.index, m["args"]
        if r.index.equals(bench_dates):
            bser = bench_series(bench_dates, bench_args)
            for k in ("equal_weight_buy_hold", "nifty50_buy_hold"):
                if k in bser:
                    sig_rows.append(dict(agent=name, vs=k, **significance(r.values, bser[k][0])))
    bser = bench_series(bench_dates, bench_args)
    for k, (br, tn) in bser.items():
        full["BM:" + k] = perf(br, tn, dates=bench_dates)

    tab = pd.DataFrame(full).T
    tab.index.name = "agent"
    tab.to_csv(C.OUT / "summary_rl.csv")
    core = ["total_return", "cagr", "sharpe", "sortino", "max_drawdown", "calmar", "annual_turnover", "final_value_inr"]
    print(f"\nPORTFOLIO (test {bench_dates[0].date()} -> {bench_dates[-1].date()}, after transaction costs)\n",
          tab[[c for c in core if c in tab]].astype(float).round(4).to_string())
    print_paper_tables(full)
    if sig_rows:
        s = pd.DataFrame(sig_rows)
        s.to_csv(C.OUT / "summary_rl_significance.csv", index=False)
        print("\nSIGNIFICANCE vs benchmark (paired t-test on daily returns; bootstrap 95% CI of Sharpe difference)\n",
              s[["agent", "vs", "mean_daily_excess", "p_value_ttest", "sharpe_diff", "sharpe_diff_ci_low",
                 "sharpe_diff_ci_high", "p_value_bootstrap"]].round(4).to_string(index=False))
    print("\nfull metrics -> outputs/summary_rl.csv")


# metric rows of Liu et al. Table II and Chen et al. Table IV, in the papers' order
LIU_ROWS = [("time_in_market", "Time in Market (%)", "pct"), ("total_return", "Cumulative Return (%)", "pct"),
            ("cagr", "CAGR (%)", "pct"), ("sharpe", "Sharpe Ratio", "f"), ("sortino", "Sortino Ratio", "f"),
            ("smart_sharpe", "Smart Sharpe", "f"), ("max_drawdown", "Max Drawdown (%)", "pct"),
            ("longest_dd_days", "Longest Drawdown (days)", "int"), ("ann_vol", "Volatility (Ann.) (%)", "pct"),
            ("calmar", "Calmar Ratio", "f"), ("gain_pain", "Gain/Pain Ratio", "f"),
            ("profit_factor", "Profit Factor", "f"), ("payoff_ratio", "Payoff Ratio", "f"),
            ("tail_ratio", "Tail Ratio", "f"), ("omega", "Omega Ratio", "f"), ("ulcer_index", "Ulcer Index", "f"),
            ("recovery_factor", "Recovery Factor", "f"), ("serenity_index", "Serenity Index", "f"),
            ("win_month", "Win Month (%)", "pct")]
CHEN_ROWS = [("total_return", "Total Return", "pct"), ("max_drawdown", "Max Drawdown", "pct"),
             ("n_trades", "Total Trades (rebalances >1%)", "int"), ("win_rate", "Win Rate (daily)", "pct"),
             ("best_day", "Best Day", "pct"), ("worst_day", "Worst Day", "pct")]


def _fmt(v, kind):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(v):
        return "-"
    return f"{v * 100:.2f}" if kind == "pct" else (f"{v:.0f}" if kind == "int" else f"{v:.2f}")


def paper_table(full, rows):
    return pd.DataFrame({name: [_fmt(m.get(k), kind) for k, _, kind in rows] for name, m in full.items()},
                        index=[label for _, label, _ in rows])


def print_paper_tables(full, title=""):
    print(f"\nLIU et al. TABLE II STYLE{title}\n", paper_table(full, LIU_ROWS).to_string())
    print(f"\nCHEN et al. TABLE IV STYLE{title}  (daily-rebalanced portfolio: trade = rebalance >1%, win/best/worst per day)\n",
          paper_table(full, CHEN_ROWS).to_string())


def run_metrics(run_dir):
    """Recompute all metrics of a finished RL run from its saved daily files (works for old runs too)."""
    m = json.load(open(run_dir / "metrics.json"))
    e = pd.read_csv(run_dir / "test_equity.csv", parse_dates=["date"]).set_index("date")
    wf = run_dir / "test_weights.csv"
    w = pd.read_csv(wf, index_col=0).values if wf.exists() else None
    r = e["net_return"]
    met = perf(r.values, e["turnover"].values, rf_annual=m["args"].get("rf", 0.0), weights=w, dates=r.index)
    return m["tag"], met, r, m


_FEAT_CACHE = {}


def bench_series(dates, args):
    """Benchmark daily returns on the given test dates, using the run's feature file and cost."""
    path = args.get("features", str(C.PROC / "features.csv"))
    if path not in _FEAT_CACHE:
        _FEAT_CACHE[path] = load_features(path)
    df, inp, tgt = _FEAT_CACHE[path]
    nifty = df["m_nifty_ret1"].shift(-1).loc[dates].values if "m_nifty_ret1" in df else None
    return bench_returns(df.loc[dates, tgt].values, [t.replace("tgt_", "") for t in tgt], nifty,
                         args.get("cost", 0.001))


if __name__ == "__main__":
    main()
