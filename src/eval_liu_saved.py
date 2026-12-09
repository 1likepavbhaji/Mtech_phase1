"""
Evaluate SAVED Liu-style agents (outputs/rl/liu/<tag>/model.pt) on any date range, without retraining.

    python -m src.eval_liu_saved --features data/processed/liu_sp500_weekly_ext.csv \
        --start 2024-05-01 --end 2025-11-30 --out outputs/analysis/unseen_2024_2025

For every run the state is normalised exactly as in its own training (the mean / std of its training period),
and the LSTM forecast for the new weeks comes from the SAME saved forecaster (no retraining), applied with the
normalisation of its own training period.  Each run is first re-evaluated on its original test period with the
greedy policy and must reproduce the stored greedy return, which checks that the model was rebuilt correctly.
Runs that used the QLSTM forecast are skipped (only the LSTM forecast is extended).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as C
from .a3c import evaluate_policy
from .agents import make_agent
from .common import load_features, make_windows, zscore_apply, zscore_fit
from .liu_env import LiuEnv
from .metrics import perf
from .qlstm import Forecaster
from .train_forecast import predict
from .train_liu import HONEST, PAPER, S_COLS, W

RUNS = C.OUT / "rl" / "liu"


def extend_signals(fc_dir, features):
    """Forecasts of the saved forecaster for every week of `features` (same input / target normalisation)."""
    m = json.load(open(fc_dir / "metrics.json"))
    a = m["args"]
    if a["model"] != "lstm":
        raise ValueError("only the LSTM forecaster is supported")
    df, inp, tgt = load_features(features)
    inp = [c for c in inp if c.startswith(tuple(a["input_prefix"]))]
    a_end = int(df.index.searchsorted(pd.Timestamp(a["val_start"])))
    X, Y = df[inp].values.astype(np.float64), df[tgt].values.astype(np.float64)
    mu, sd = zscore_fit(X, a_end)
    ymu, ysd = Y[:a_end].mean(0), Y[:a_end].std(0)
    xs, _, rows = make_windows(zscore_apply(X, mu, sd), Y, a["lookback"])
    model = Forecaster(len(inp), len(tgt), a["hidden"], False)
    model.load_state_dict(torch.load(fc_dir / "model.pt", map_location="cpu"))
    R, _ = predict(model, xs, torch.device("cpu"))
    return pd.Series(R[:, 0] * ysd[0] + ymu[0], index=df.index[rows], name="sig")


def ret(m):
    return float(np.prod(1 + m) - 1)


def evaluate_run(run_dir, df_all, sig_cache, start, end, n_samples):
    m = json.load(open(run_dir / "metrics.json"))
    a = m["args"]
    if a["agent"] == "random" or a["protocol"] in ("custom", "months") or not (run_dir / "model.pt").exists():
        return None
    sig_path = a["signals"]
    use_sig = sig_path != "none"
    if use_sig and "qlstm" in sig_path.lower():
        return None
    df = df_all.copy()
    if use_sig:
        fc_dir = (C.ROOT / sig_path).parent if not Path(sig_path).is_absolute() else Path(sig_path).parent
        key = str(fc_dir.resolve())
        if key not in sig_cache:
            sig_cache[key] = extend_signals(fc_dir, args_features)
        df["sig"] = sig_cache[key].reindex(df.index)
    cols = S_COLS + (["sig"] if use_sig else [])
    if a["protocol"] == "paper":
        fit, test0 = df.loc[PAPER[0]:PAPER[1]], df.loc[PAPER[0]:PAPER[1]]
    else:
        fit, test0 = df.loc[HONEST["train"][0]:HONEST["train"][1]], df.loc[HONEST["test"][0]:HONEST["test"][1]]
    mu, sd = fit[cols].mean(), fit[cols].std() + 1e-12

    def env(d):
        Z = ((d[cols] - mu) / sd).clip(-5, 5)
        return LiuEnv(prices=d["raw_close"].values, rets_next=d["tgt_SP500"].values, feats=Z[S_COLS].values,
                      signals=Z[["sig"]].values if use_sig else None, cost=a["cost"], reward=a["reward"])

    probe = env(test0)
    model = make_agent(a["agent"], probe.obs_dim, probe.act_dim, hidden=a["hidden"], n_qubits=a["qubits"],
                       depth=a["depth"], encoding=a["encoding"], backend=a.get("backend") or "torch", discrete=True, arch=a.get("arch", "liu"))
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))

    # check: greedy return on the original test period must equal the stored one
    r0, *_ = evaluate_policy(model, env(test0), deterministic=True)
    stored = m["eval_greedy"]["total_return"]
    check = abs(ret(r0) - stored) < 1e-6

    new = df.loc[start:end]
    if new[cols].isna().any().any():
        raise SystemExit(f"{run_dir.name}: missing values in the new period")
    rg, *_ = evaluate_policy(model, env(new), deterministic=True)
    samp = []
    for k in range(n_samples):
        torch.manual_seed(a["seed"] + k)
        rs, *_ = evaluate_policy(model, env(new), deterministic=False)
        samp.append(rs)
    pg = perf(rg, dates=new.index, periods=W)
    s_tot = np.array([ret(x) for x in samp])
    return dict(tag=run_dir.name, agent=a["agent"], protocol=a["protocol"], signals="LSTM" if use_sig else "none",
                encoding=a["encoding"] if a["agent"] == "qa3c" else "-", qubits=a["qubits"] if a["agent"] == "qa3c" else 0,
                seed=a["seed"], reproduced=check,
                orig_test_sampled=100 * m["eval_sampled"]["total_return"],
                new_greedy=100 * ret(rg), new_greedy_sharpe=float(np.nan_to_num(pg["sharpe"])),
                new_greedy_mdd=100 * pg["max_drawdown"], new_greedy_in_market=100 * pg["time_in_market"],
                new_sampled_mean=100 * s_tot.mean(), new_sampled_p5=100 * np.quantile(s_tot, 0.05),
                new_sampled_p95=100 * np.quantile(s_tot, 0.95))


def main():
    global args_features
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(C.PROC / "liu_sp500_weekly_ext.csv"))
    ap.add_argument("--start", default="2024-05-01")
    ap.add_argument("--end", default="2025-11-30")
    ap.add_argument("--samples", type=int, default=20, help="sampled-action evaluations per run")
    ap.add_argument("--tags", nargs="*", default=None, help="default: every saved run")
    ap.add_argument("--out", default=str(C.OUT / "analysis" / "unseen_2024_2025"))
    a = ap.parse_args()
    args_features = a.features
    torch.set_num_threads(1)
    df = pd.read_csv(a.features, index_col=0, parse_dates=True)
    new = df.loc[a.start:a.end]
    bh = perf(new["tgt_SP500"].values, dates=new.index, periods=W)
    print(f"new period {new.index[0].date()} -> {new.index[-1].date()} ({len(new)} weeks) | "
          f"buy & hold {100 * bh['total_return']:+.2f}% sharpe {bh['sharpe']:.2f} mdd {100 * bh['max_drawdown']:.2f}%")
    dirs = [RUNS / t for t in a.tags] if a.tags else sorted(p for p in RUNS.iterdir() if (p / "metrics.json").exists())
    rows, cache = [], {}
    for d in dirs:
        r = evaluate_run(d, df, cache, a.start, a.end, a.samples)
        if r is None:
            continue
        rows.append(r)
        print(f"{r['tag']:45s} reproduced={r['reproduced']!s:5s} orig test {r['orig_test_sampled']:+7.2f}% | "
              f"new: greedy {r['new_greedy']:+7.2f}%  sampled mean {r['new_sampled_mean']:+7.2f}% "
              f"({r['new_sampled_p5']:+.1f} .. {r['new_sampled_p95']:+.1f})")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "runs.csv", index=False)
    json.dump(dict(start=str(new.index[0].date()), end=str(new.index[-1].date()), weeks=len(new),
                   buy_hold_return=100 * bh["total_return"], buy_hold_sharpe=bh["sharpe"],
                   buy_hold_mdd=100 * bh["max_drawdown"]), open(out / "period.json", "w"), indent=2)
    print("saved ->", out)


args_features = None
if __name__ == "__main__":
    main()
