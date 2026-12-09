"""
Walk-forward evaluation: 5 expanding windows. Each window trains on everything before it, validates on the next
6 months and tests on the following 12 months. The 5 test periods tile Jul 2021 -> end of data with no gaps,
so the stitched test results are one continuous ~5-year out-of-sample track record.

    python -m src.walkforward                    # run everything (finished runs are skipped -> safe to restart)
    python -m src.walkforward --windows 1 2      # only some windows
    python -m src.walkforward --seed 1           # RL agents with another seed (tags get _s1)
    python -m src.walkforward --dry-run          # just print the commands
    python -m src.walkforward --summary          # only rebuild the tables (also run automatically at the end)
    python -m src.walkforward --exp fx           # the USD/INR experiment (Chen et al. setup) instead of the 5 stocks

Outputs (stocks): outputs/forecast/wf/w<k>/, outputs/rl/wf/w<k>/, outputs/walkforward_*.csv
Outputs (fx)    : outputs/forecast/fx/wf/w<k>/, outputs/rl/fx/wf/w<k>/, outputs/walkforward_fx_*.csv
"""
import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from . import config as C
from .common import load_features
from .compare import bench_series, print_paper_tables
from .metrics import perf, significance

#        val_start     test_start    test_end (None = end of data)
WINDOWS = {
    1: ("2021-01-01", "2021-07-01", "2022-06-30"),
    2: ("2022-01-01", "2022-07-01", "2023-06-30"),
    3: ("2023-01-01", "2023-07-01", "2024-06-30"),
    4: ("2024-01-01", "2024-07-01", "2025-06-30"),
    5: ("2025-01-01", "2025-07-01", None),
}
FC = {"lstm": ["--model", "lstm"], "qlstm": ["--model", "qlstm", "--encoding", "angle_ry"]}
AGENTS = {   # tag: (agent args, forecaster whose signals it uses or None)
    "a3c_noforecast": (["--agent", "a3c"], None),
    "a3c_lstm": (["--agent", "a3c"], "lstm"),
    "qa3c_noforecast": (["--agent", "qa3c", "--workers", "2"], None),
    "qa3c_qlstm": (["--agent", "qa3c", "--workers", "2"], "qlstm"),
}
_FXF = str(C.PROC / "fx_features.csv")
EXPS = {
    # 5 NIFTY stocks + cash, continuous portfolio weights
    "stocks": dict(fc_root=("forecast", "wf"), rl_root=("rl", "wf"), fc_tag="wf", rl_tag="wf",
                   rl_module="src.train_rl", bl_args=["--target", "paper"],
                   fc_args=["--target", "paper", "--inputs", "paper"], out_prefix="walkforward"),
    # USD/INR, Chen et al. hold/buy/sell; QLSTM on price (px_) + macro (m_) inputs, +/-0.5 % within 5 days
    "fx": dict(fc_root=("forecast", "fx", "wf"), rl_root=("rl", "fx", "wf"), fc_tag="fx/wf", rl_tag="wf",
               rl_module="src.train_fx",
               bl_args=["--features", _FXF, "--target", "paper", "--threshold", "0.005", "--input-prefix", "px_", "m_"],
               fc_args=["--features", _FXF, "--target", "paper", "--threshold", "0.005", "--input-prefix", "px_", "m_"],
               out_prefix="walkforward_fx"),
}
E = EXPS["stocks"]


def split_args(w):
    v, t, e = WINDOWS[w]
    return ["--val-start", v, "--test-start", t] + (["--test-end", e] if e else [])


def fc_dir(w, name):
    return C.OUT.joinpath(*E["fc_root"], f"w{w}", name)


def rl_dir(w, tag):
    return C.OUT.joinpath(*E["rl_root"], f"w{w}", tag)


def sfx(seed):
    return "" if seed == C.SEED else f"_s{seed}"


def run(args, done_file, dry):
    cmd = [sys.executable, "-m", *args]
    if done_file.exists():
        print(f"[skip] {done_file.parent.relative_to(C.OUT)} already done")
        return
    print("\n>>>", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True, cwd=C.ROOT)


def run_window(w, seed, dry):
    sp = split_args(w)
    run(["src.forecast_baselines", *E["bl_args"], *sp, "--out", str(fc_dir(w, "baselines_paper.json"))],
        fc_dir(w, "baselines_paper.json"), dry)
    for name, margs in FC.items():
        tag = f"{E['fc_tag']}/w{w}/{name}"
        run(["src.train_forecast", *margs, *E["fc_args"], *sp, "--tag", tag], fc_dir(w, name) / "metrics.json", dry)
    for tag, (aargs, fc) in AGENTS.items():
        sig = str(fc_dir(w, fc) / "signals.csv") if fc else "none"
        full = f"{E['rl_tag']}/w{w}/{tag}{sfx(seed)}"
        run([E["rl_module"], *aargs, "--signals", sig, "--seed", str(seed), *sp, "--tag", full],
            rl_dir(w, tag + sfx(seed)) / "metrics.json", dry)


def stitched_benchmarks(dates, args):
    """{name: (daily returns, turnover or None)} on the given test dates"""
    if E is EXPS["fx"]:
        from .compare_fx import fx_benchmarks
        return {k: (v, None) for k, v in fx_benchmarks(dates, args).items() if k != "cash"}
    b = bench_series(dates, args)
    return {k: b[k] for k in ("equal_weight_daily_rebal", "nifty50_buy_hold") if k in b}


def summary(seed):
    # ---------- forecasting ----------
    rows = []
    for w in WINDOWS:
        b = fc_dir(w, "baselines_paper.json")
        entries = []
        if b.exists():
            entries.append(("logistic", json.load(open(b))["test"]["logistic"]))
        for name in FC:
            p = fc_dir(w, name) / "metrics.json"
            if p.exists():
                entries.append((name, json.load(open(p))["test"]))
        for name, t in entries:
            rows.append(dict(window=w, model=name, accuracy=t["accuracy"], always_up=t["frac_up"],
                             balanced_acc=t["balanced_acc"], auc=t["auc"], ic=t["ic"]))
    f = pd.DataFrame(rows)
    if len(f):
        f.to_csv(C.OUT / f"{E['out_prefix']}_forecast.csv", index=False)
        print("\nFORECASTING by window (test, paper target)\n", f.round(3).to_string(index=False))
        print("\nFORECASTING average over windows\n",
              f.groupby("model")[["accuracy", "always_up", "balanced_acc", "auc", "ic"]].mean().round(3).to_string())

    # ---------- RL: per window ----------
    rows, stitched = [], {}
    for w in WINDOWS:
        bm_done = False
        for tag in AGENTS:
            d = rl_dir(w, tag + sfx(seed))
            if not (d / "metrics.json").exists():
                continue
            m = json.load(open(d / "metrics.json"))
            t = m["test"]
            rows.append(dict(window=w, agent=tag, total_return=t["total_return"], sharpe=t["sharpe"],
                             max_dd=t["max_drawdown"], turnover=t.get("annual_turnover")))
            e = pd.read_csv(d / "test_equity.csv", parse_dates=["date"]).set_index("date")
            wts = pd.read_csv(d / "test_weights.csv", index_col=0, parse_dates=True)
            stitched.setdefault(tag, []).append((e["net_return"], e["turnover"], wts))
            if not bm_done:
                for k in ("equal_weight_buy_hold", "nifty50_buy_hold", "buy_hold_usd"):
                    if k in m["benchmarks_test"]:
                        b = m["benchmarks_test"][k]
                        rows.append(dict(window=w, agent="BM:" + k, total_return=b["total_return"],
                                         sharpe=b["sharpe"], max_dd=b["max_drawdown"]))
                for k, (br, tn) in stitched_benchmarks(e.index, m["args"]).items():
                    stitched.setdefault("BM:" + k, []).append(
                        (pd.Series(br, index=e.index), None if tn is None else pd.Series(tn, index=e.index), None))
                bm_done = True
    r = pd.DataFrame(rows)
    if not len(r):
        print("\nno RL results yet")
        return
    r.to_csv(C.OUT / f"{E['out_prefix']}_rl_by_window{sfx(seed)}.csv", index=False)
    print(f"\nPORTFOLIO by window (test, after costs){' seed ' + str(seed) if sfx(seed) else ''}")
    print(r.pivot_table(index="agent", columns="window", values="total_return").map(lambda x: f"{x:+.1%}").to_string())
    print("\nSharpe by window")
    print(r.pivot_table(index="agent", columns="window", values="sharpe").round(2).to_string())

    # ---------- RL: stitched track record ----------
    full, series = {}, {}
    for name, parts in stitched.items():
        r = pd.concat([p[0] for p in parts]).sort_index()
        tn = None if parts[0][1] is None else pd.concat([p[1] for p in parts]).sort_index().values
        wt = None if parts[0][2] is None else pd.concat([p[2] for p in parts]).sort_index().values
        full[name] = dict(start=str(r.index[0].date()), end=str(r.index[-1].date()), windows=len(parts),
                          **perf(r.values, tn, weights=wt, dates=r.index))
        series[name] = r
    s = pd.DataFrame(full).T
    s.index.name = "agent"
    s.to_csv(C.OUT / f"{E['out_prefix']}_rl_stitched{sfx(seed)}.csv")
    core = ["start", "end", "windows", "total_return", "cagr", "sharpe", "sortino", "max_drawdown", "calmar",
            "final_value_inr"]
    print("\nSTITCHED out-of-sample track record (all test windows back to back, Rs 10 lakh start, after costs)\n",
          s[core].to_string())
    print_paper_tables(full, " - stitched walk-forward")
    sig = []
    for name, r in series.items():
        if name.startswith("BM:"):
            continue
        for k in [n for n in series if n.startswith("BM:")]:
            if series[k].index.equals(r.index):
                sig.append(dict(agent=name, vs=k[3:], **significance(r.values, series[k].values)))
    if sig:
        g = pd.DataFrame(sig)
        g.to_csv(C.OUT / f"{E['out_prefix']}_rl_significance{sfx(seed)}.csv", index=False)
        print("\nSIGNIFICANCE vs benchmark (stitched)\n",
              g[["agent", "vs", "mean_daily_excess", "p_value_ttest", "sharpe_diff", "sharpe_diff_ci_low",
                 "sharpe_diff_ci_high", "p_value_bootstrap"]].round(4).to_string(index=False))


def main():
    global E
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPS), default="stocks", help="stocks = 5 NIFTY stocks; fx = USD/INR")
    ap.add_argument("--windows", type=int, nargs="*", default=list(WINDOWS))
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true", help="only print / save the summary tables")
    a = ap.parse_args()
    E = EXPS[a.exp]
    if not a.summary:
        for w in a.windows:
            print(f"\n==================== WINDOW {w}: val {WINDOWS[w][0]}  test {WINDOWS[w][1]} -> "
                  f"{WINDOWS[w][2] or 'end'} ====================")
            run_window(w, a.seed, a.dry_run)
    if not a.dry_run:
        summary(a.seed)


if __name__ == "__main__":
    main()
