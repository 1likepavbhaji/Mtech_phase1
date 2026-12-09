"""
Train + evaluate a portfolio agent (classical A3C or QA3C) on a chosen forecast-signal source.

    # classical A3C, no forecasts
    python -m src.train_rl --agent a3c --signals none --tag a3c_noforecast
    # classical A3C + LSTM forecasts
    python -m src.train_rl --agent a3c --signals outputs/forecast/lstm/signals.csv --tag a3c_lstm
    # QA3C + QLSTM forecasts, with the RL-side encoding of your choice
    python -m src.train_rl --agent qa3c --encoding dense_angle \
           --signals outputs/forecast/qlstm_angle_ry/signals.csv --tag qa3c_dense_qlstm

Outputs -> outputs/rl/<tag>/ : metrics.json (val/test + benchmarks), test_equity.csv, test_weights.csv, train_log.csv
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from . import config as C
from .a3c import evaluate_policy, train_a3c
from .agents import count_params
from .agents import make_agent
from .common import add_split_args, get_split, load_features, set_seed
from .metrics import bench_returns, perf, significance
from .portfolio_env import PortfolioEnv


def build_state(df, inp, tgt, signals_path, a_end):
    """State features for each row of df. Scalers are fit on TRAIN rows only."""
    stocks = [t.replace("tgt_", "") for t in tgt]
    cols = [f"{s}_{f}" for s in stocks for f in ("ret5", "vol20", "rsi14")] + [c for c in inp if c.startswith("m_")]
    X = df[cols].values.astype(np.float64)
    mu, sd = X[:a_end].mean(0), X[:a_end].std(0) + 1e-8
    X = np.clip((X - mu) / sd, -5, 5)
    names = list(cols)
    if signals_path and signals_path != "none":
        sig = pd.read_csv(signals_path, index_col=0, parse_dates=True).reindex(df.index)
        pred = sig[[f"pred_{s}" for s in stocks]].values
        pup = sig[[f"pup_{s}" for s in stocks]].values
        psd = np.nanstd(pred[:a_end], axis=0) + 1e-8
        X = np.hstack([X, np.clip(pred / psd, -5, 5), (pup - 0.5) * 4])
        names += [f"pred_{s}" for s in stocks] + [f"pup_{s}" for s in stocks]
        ok = ~np.isnan(X).any(1)
    else:
        ok = np.ones(len(df), bool)
        first = 0
    return np.nan_to_num(X), names, ok


def benchmarks(df, tgt, test_sl, cost):
    """returns ({name: metrics}, {name: (daily returns, turnover)}) over the test rows"""
    nifty = df["m_nifty_ret1"].shift(-1).values[test_sl] if "m_nifty_ret1" in df else None
    series = bench_returns(df[tgt].values[test_sl], [t.replace("tgt_", "") for t in tgt], nifty, cost)
    dates = df.index[test_sl]
    return {k: perf(r, tn, dates=dates) for k, (r, tn) in series.items()}, series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(C.PROC / "features.csv"))
    ap.add_argument("--signals", default="none")
    ap.add_argument("--agent", choices=["a3c", "qa3c"], default="a3c")
    ap.add_argument("--encoding", default="angle_ry")
    ap.add_argument("--qubits", type=int, default=6)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--ep-len", type=int, default=126)
    ap.add_argument("--n-steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--cost", type=float, default=0.001)
    ap.add_argument("--dd-penalty", type=float, default=0.5)
    ap.add_argument("--cash-rate", type=float, default=0.0)
    ap.add_argument("--rf", type=float, default=0.0, help="annual risk-free rate for Sharpe/Sortino")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    add_split_args(ap)
    a = ap.parse_args()

    set_seed(a.seed)
    torch.set_num_threads(1)
    tag = a.tag or f"{a.agent}_{a.encoding if a.agent == 'qa3c' else 'classical'}"
    out = C.OUT / "rl" / tag; out.mkdir(parents=True, exist_ok=True)

    df, inp, tgt = load_features(a.features)
    df, a_end, b_end = get_split(df, a)
    X, names, ok = build_state(df, inp, tgt, a.signals, a_end)
    R = df[tgt].values
    first = int(np.argmax(ok))                      # first row where signals exist
    tr, va, te = slice(first, a_end), slice(a_end, b_end), slice(b_end, None)
    print(f"rows train/val/test = {a_end - first}/{b_end - a_end}/{len(df) - b_end}  state dim={X.shape[1]}+{len(tgt) + 1}")
    print("test period:", df.index[b_end].date(), "->", df.index[-1].date())

    env_kw = dict(cost=a.cost, dd_penalty=a.dd_penalty, cash_rate_annual=a.cash_rate)
    train_kw = dict(obs_feats=X[tr], rets_next=R[tr], ep_len=a.ep_len, **env_kw)
    val_env = PortfolioEnv(X[va], R[va], **env_kw)
    test_env = PortfolioEnv(X[te], R[te], **env_kw)
    agent_kw = dict(kind=a.agent, hidden=a.hidden, n_qubits=a.qubits, depth=a.depth, encoding=a.encoding)
    sharpe_fn = lambda r: perf(r, rf_annual=a.rf)["sharpe"]

    model, st = train_a3c(agent_kw, train_kw, val_env, sharpe_fn, workers=a.workers, episodes=a.episodes,
                          n_steps=a.n_steps, lr=a.lr, gamma=a.gamma, beta=a.entropy, eval_every=a.eval_every,
                          seed=a.seed)
    q, c = count_params(model)
    res = {"tag": tag, "args": vars(a), "quantum_params": q, "classical_params": c, "best_episode": st["best_ep"]}
    for name, env, sl in (("val", val_env, va), ("test", test_env, te)):
        r, tn, w = evaluate_policy(model, env)
        dates = df.index[sl]
        res[name] = perf(r, tn, rf_annual=a.rf, weights=w, dates=dates)
        if name == "test":
            r_test = r
            pd.DataFrame({"date": dates, "net_return": r, "equity_inr": 1e6 * np.cumprod(1 + r), "turnover": tn}).to_csv(out / "test_equity.csv", index=False)
            pd.DataFrame(w, index=dates, columns=[t.replace("tgt_", "") for t in tgt] + ["CASH"]).to_csv(out / "test_weights.csv")
            res["test_avg_weights"] = dict(zip([t.replace("tgt_", "") for t in tgt] + ["CASH"], map(float, w.mean(0))))
    res["benchmarks_test"], bser = benchmarks(df, tgt, te, a.cost)
    res["significance_test"] = {k: significance(r_test, bser[k][0])
                                for k in ("equal_weight_buy_hold", "nifty50_buy_hold") if k in bser}
    pd.DataFrame(st["evals"], columns=["episode", "val_sharpe"]).to_csv(out / "train_log.csv", index=False)
    pd.DataFrame({"episode_return": st["returns"]}).to_csv(out / "episode_returns.csv", index=False)
    json.dump(res, open(out / "metrics.json", "w"), indent=2)
    torch.save(model.state_dict(), out / "model.pt")
    print(f"\n=== {tag} (quantum params={q}, classical params={c}) ===")
    for k in ("val", "test"):
        m = res[k]
        print(f"{k:4s} ret={m['total_return']:+.2%} cagr={m['cagr']:+.2%} sharpe={m['sharpe']:.2f} mdd={m['max_drawdown']:.2%} "
              f"turnover/yr={m['annual_turnover']:.1f}x final=Rs {m['final_value_inr']:,.0f}")
    for k in ("equal_weight_daily_rebal", "equal_weight_buy_hold", "nifty50_buy_hold"):
        if k in res["benchmarks_test"]:
            m = res["benchmarks_test"][k]
            print(f"BM {k:26s} ret={m['total_return']:+.2%} sharpe={m['sharpe']:.2f} mdd={m['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
