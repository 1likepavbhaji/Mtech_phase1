"""
Results table for the USD/INR experiment.      python -m src.compare_fx
-> outputs/summary_fx_forecast.csv, outputs/summary_fx_rl.csv, outputs/summary_fx_significance.csv
Forecasts: outputs/forecast/fx/*   Agents: outputs/rl/fx/*   (walk-forward runs in .../wf/ are summarised by
`python -m src.walkforward --exp fx --summary`)
"""
import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from .compare import paper_table, print_paper_tables, run_metrics
from .metrics import perf, significance
from .train_fx import buy_hold_usd

CHEN_FX_ROWS = [("total_return", "Total Return", "pct"), ("max_drawdown", "Max Drawdown", "pct"),
                ("round_trips", "Total Trades (round trips)", "int"), ("trade_win_rate", "Win Rate", "pct"),
                ("best_trade_pct", "Best Trade (%)", "f"), ("worst_trade_pct", "Worst Trade (%)", "f"),
                ("sum_trade_pct", "Sum of trade returns (%)", "f"),
                ("avg_exposure", "Avg USD exposure", "pct")]


def forecast_table(root):
    rows = []
    for p in sorted(root.glob("*/metrics.json")):
        m = json.load(open(p)); t = m["test"]; ar = m["args"]
        rows.append(dict(model=p.parent.name, inputs=" ".join(ar.get("input_prefix") or ["all"]),
                         threshold=ar.get("threshold"), q_params=m["quantum_params"], c_params=m["classical_params"],
                         accuracy=t["accuracy"], always_majority=t["majority_acc"], balanced_acc=t["balanced_acc"],
                         auc=t["auc"], ic=t["ic"], n_labelled=t["n_labelled"]))
    for b in sorted(root.glob("baselines*.json")):
        for k, v in json.load(open(b))["test"].items():
            rows.append(dict(model=f"BL:{k} ({b.stem})", accuracy=v["accuracy"], always_majority=v["majority_acc"],
                             balanced_acc=v["balanced_acc"], auc=v["auc"], ic=v["ic"], n_labelled=v["n_labelled"]))
    return pd.DataFrame(rows)


def agent_metrics(run_dir):
    name, met, r, m = run_metrics(run_dir)
    tr = m["test"].get("trades", {})
    met.update(round_trips=tr.get("round_trips"), trade_win_rate=tr.get("win_rate"),
               best_trade_pct=tr.get("best_trade_pct"), worst_trade_pct=tr.get("worst_trade_pct"), sum_trade_pct=tr.get("sum_trade_pct"))
    return name, met, r, m


def fx_benchmarks(dates, args):
    df = pd.read_csv(args["features"], index_col=0, parse_dates=True)
    R = df.loc[dates, [c for c in df.columns if c.startswith("tgt_")][0]].values
    return {"buy_hold_usd": buy_hold_usd(R, args["cost"], args["carry"]),
            "buy_hold_usd_no_carry": buy_hold_usd(R, args["cost"], 0.0),
            "cash": np.zeros(len(R))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="fx", help="fx (USD/INR) or fx_twd (USD/TWD replication)")
    g = ap.parse_args().group
    pair = "USD/TWD" if "twd" in g else "USD/INR"
    pre = f"summary_{g}"
    f = forecast_table(C.OUT / "forecast" / g)
    if len(f):
        f.to_csv(C.OUT / f"{pre}_forecast.csv", index=False)
        print(f"\n{pair} FORECASTING (test set)\n", f.round(3).to_string(index=False))

    runs = sorted((C.OUT / "rl" / g).glob("*/metrics.json"))
    if not runs:
        print(f"\nno {pair} agents yet"); return
    full, sig, dates0 = {}, [], None
    for p in runs:
        name, met, r, m = agent_metrics(p.parent)
        full[name] = dict(q_params=m["quantum_params"], c_params=m["classical_params"], **met)
        if dates0 is None:
            dates0, args0 = r.index, m["args"]
        if r.index.equals(dates0):
            sig.append(dict(agent=name, vs="buy_hold_usd", **significance(r.values, fx_benchmarks(dates0, args0)["buy_hold_usd"])))
    for k, br in fx_benchmarks(dates0, args0).items():
        full["BM:" + k] = perf(br, dates=dates0)
    tab = pd.DataFrame(full).T
    tab.index.name = "agent"
    tab.to_csv(C.OUT / f"{pre}_rl.csv")
    core = ["total_return", "cagr", "sharpe", "sortino", "max_drawdown", "calmar", "avg_exposure", "round_trips",
            "final_value_inr"]
    print(f"\n{pair} AGENTS (test {dates0[0].date()} -> {dates0[-1].date()}; cost {args0['cost']:.3%}, "
          f"carry {args0['carry']:.1%}/yr)\n", tab[[c for c in core if c in tab]].to_string())
    print_paper_tables(full, f" - {pair}")
    print(f"\nCHEN et al. TABLE IV STYLE - {pair}, real round trips\n", paper_table(full, CHEN_FX_ROWS).to_string())
    if sig:
        s = pd.DataFrame(sig)
        s.to_csv(C.OUT / f"{pre}_significance.csv", index=False)
        print("\nSIGNIFICANCE vs buy & hold USD\n", s[["agent", "mean_daily_excess", "p_value_ttest", "sharpe_diff",
              "sharpe_diff_ci_low", "sharpe_diff_ci_high", "p_value_bootstrap"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
