"""
Train + evaluate a USD/INR trading agent (A3C or QA3C, discrete hold/buy/sell) - Chen et al. (2025) setup.

    # no forecast
    python -m src.train_fx --agent a3c  --signals none --tag a3c_noforecast
    # with QLSTM forecast signals (P(up), P(down))
    python -m src.train_fx --agent qa3c --signals outputs/forecast/fx/qlstm_macro/signals.csv --tag qa3c_qlstm
    # exact paper settings (no costs, no carry, lr 1e-5, 2000 episodes - slow)
    python -m src.train_fx --agent qa3c ... --cost 0 --carry 0 --lr 1e-5 --episodes 2000

Outputs -> outputs/rl/fx/<tag>/ : metrics.json (all metrics, Chen-style trade stats, benchmarks, significance),
           test_equity.csv, test_weights.csv (USD, CASH), test_actions.csv, test_trades.csv, train_log.csv, model.pt
Benchmark: buy & hold USD with the same entry cost and carry (+ the same without carry), and cash (0 %).
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from . import config as C
from .a3c import evaluate_policy, train_a3c
from .agents import count_params
from .common import add_split_args, get_split, set_seed
from .fx_env import FXEnv
from .metrics import perf, significance

AG = ["ag_price_ma20", "ag_price_ma60", "ag_ma5_ma20", "ag_relvol20"]


def trade_stats(trades):
    t = np.asarray(trades, float)
    if not len(t):
        return dict(round_trips=0, win_rate=float("nan"), best_trade_pct=float("nan"), worst_trade_pct=float("nan"),
                    avg_trade_pct=float("nan"), sum_trade_pct=0.0)
    return dict(round_trips=int(len(t)), win_rate=float(np.mean(t > 0)), best_trade_pct=float(t.max()),
                worst_trade_pct=float(t.min()), avg_trade_pct=float(t.mean()), sum_trade_pct=float(t.sum()))


def buy_hold_usd(rets, cost, carry):
    r = np.asarray(rets, float) - carry / 252
    r[0] -= cost
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(C.PROC / "fx_features.csv"))
    ap.add_argument("--signals", default="none")
    ap.add_argument("--agent", choices=["a3c", "qa3c"], default="qa3c")
    ap.add_argument("--encoding", default="angle_ry")
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=32, help="classical A3C hidden size")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--ep-len", type=int, default=252)
    ap.add_argument("--n-steps", type=int, default=30, help="rollout length (paper: 30)")
    ap.add_argument("--lr", type=float, default=1e-4, help="paper: 1e-5 with ~2000 episodes")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--entropy", type=float, default=0.05)
    ap.add_argument("--reward", choices=["chen", "logret"], default="chen")
    ap.add_argument("--cost", type=float, default=0.0002, help="per trade, fraction of traded value (paper: 0)")
    ap.add_argument("--carry", type=float, default=0.02, help="annual cost of holding USD (paper: 0)")
    ap.add_argument("--unit-usd", type=float, default=1000.0, help="size of one buy (NSE USD/INR lot = $1000)")
    ap.add_argument("--init-cash", type=float, default=1_000_000.0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--select", choices=["best", "last"], default="best",
                    help="best = snapshot with best validation Sharpe; last = final weights (as in Chen et al.)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--group", default="fx", help="outputs/rl/<group>/<tag> (e.g. fx_twd for the USD/TWD replication)")
    ap.add_argument("--seed", type=int, default=C.SEED)
    add_split_args(ap)
    a = ap.parse_args()

    set_seed(a.seed)
    torch.set_num_threads(1)
    tag = a.tag or f"{a.agent}_{'noforecast' if a.signals == 'none' else 'forecast'}"
    out = C.OUT / "rl" / a.group / tag
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.features, index_col=0, parse_dates=True)
    df, a_end, b_end = get_split(df, a)
    M = df[AG].values.astype(np.float64)
    mu, sd = M[:a_end].mean(0), M[:a_end].std(0) + 1e-12
    M = np.clip((M - mu) / sd, -5, 5)
    trend = df["ag_price_ma20"].values > 0
    tgt = [c for c in df.columns if c.startswith("tgt_")][0]
    P, R = df["raw_close"].values, df[tgt].values
    S, first = None, 0
    if a.signals != "none":
        sig = pd.read_csv(a.signals, index_col=0, parse_dates=True).reindex(df.index)
        col = [c for c in sig.columns if c.startswith("pup_")][0]
        pu = sig[col].values
        S = np.stack([pu, 1 - pu], axis=1)
        first = int(np.argmax(~np.isnan(pu)))
        if np.isnan(pu[a_end:]).any():
            raise SystemExit("signals file does not cover the val/test period - was the forecaster trained on the same split?")
    tr, va, te = slice(first, a_end), slice(a_end, b_end), slice(b_end, None)
    print(f"train {df.index[first].date()} -> {df.index[a_end - 1].date()} ({a_end - first}) | val -> "
          f"{df.index[b_end - 1].date()} ({b_end - a_end}) | test {df.index[b_end].date()} -> {df.index[-1].date()} "
          f"({len(df) - b_end})")

    def env_kw(sl, ep_len=None, seed=0):
        return dict(prices=P[sl], rets_next=R[sl], mkt_feats=M[sl], trend_up=trend[sl],
                    signals=None if S is None else S[sl], init_cash=a.init_cash, unit_usd=a.unit_usd,
                    cost=a.cost, carry=a.carry, ep_len=ep_len, reward=a.reward, seed=seed)

    val_env, test_env = FXEnv(**env_kw(va)), FXEnv(**env_kw(te))
    print(f"state dim={val_env.obs_dim}  actions=hold/buy/sell  reward={a.reward}  cost={a.cost:.4%}  carry={a.carry:.2%}/yr")
    agent_kw = dict(kind=a.agent, hidden=a.hidden, n_qubits=a.qubits, depth=a.depth, encoding=a.encoding, discrete=True)
    sharpe_fn = lambda r: float(np.nan_to_num(perf(r)["sharpe"], nan=0.0))     # all-cash policy -> 0
    model, st = train_a3c(agent_kw, env_kw(tr, a.ep_len), val_env, sharpe_fn, workers=a.workers,
                          episodes=a.episodes, n_steps=a.n_steps, lr=a.lr, gamma=a.gamma, beta=a.entropy,
                          eval_every=a.eval_every, seed=a.seed, env_cls=FXEnv, select=a.select)
    q, c = count_params(model)
    res = {"tag": tag, "experiment": "fx", "args": vars(a), "quantum_params": q, "classical_params": c,
           "best_episode": st["best_ep"]}
    for name, env, sl in (("val", val_env, va), ("test", test_env, te)):
        r, tn, w, infos = evaluate_policy(model, env, return_infos=True)
        dates = df.index[sl]
        res[name] = perf(r, tn, weights=w, dates=dates)
        res[name]["trades"] = trade_stats(env.trades)
        res[name]["n_buys"] = int(sum(i["action"] == 1 and i["turnover"] > 0 for i in infos))
        res[name]["action_counts"] = {k: int(sum(i["action"] == j for i in infos)) for j, k in enumerate(("hold", "buy", "sell"))}
        # same policy, actions SAMPLED from pi(a|s) instead of argmax (the paper does not say which it used)
        torch.manual_seed(a.seed)
        env_s = FXEnv(**env_kw(sl))
        rs, tns, ws, _ = evaluate_policy(model, env_s, deterministic=False, return_infos=True)
        res[name + "_sampled"] = perf(rs, tns, weights=ws, dates=dates)
        res[name + "_sampled"]["trades"] = trade_stats(env_s.trades)
        if name == "test":
            r_test = r
            pd.DataFrame({"date": dates, "net_return": r, "equity_inr": a.init_cash * np.cumprod(1 + r),
                          "turnover": tn}).to_csv(out / "test_equity.csv", index=False)
            pd.DataFrame(w, index=dates, columns=["USD", "CASH"]).to_csv(out / "test_weights.csv")
            pd.DataFrame({"date": dates, "action": [i["action"] for i in infos], "units_usd": [i["units"] for i in infos],
                          "price": P[sl]}).to_csv(out / "test_actions.csv", index=False)
            pd.DataFrame({"trade_pnl_pct": env.trades}).to_csv(out / "test_trades.csv", index=False)
    bh = buy_hold_usd(R[te], a.cost, a.carry)
    bh0 = buy_hold_usd(R[te], a.cost, 0.0)
    res["benchmarks_test"] = {"buy_hold_usd": perf(bh, dates=df.index[te]),
                              "buy_hold_usd_no_carry": perf(bh0, dates=df.index[te]),
                              "cash": perf(np.zeros(len(bh)), dates=df.index[te])}
    res["significance_test"] = {"buy_hold_usd": significance(r_test, bh)}
    pd.DataFrame(st["evals"], columns=["episode", "val_sharpe"]).to_csv(out / "train_log.csv", index=False)
    pd.DataFrame({"episode_return": st["returns"]}).to_csv(out / "episode_returns.csv", index=False)
    json.dump(res, open(out / "metrics.json", "w"), indent=2)
    torch.save(model.state_dict(), out / "model.pt")

    print(f"\n=== {tag} (quantum params={q}, classical params={c}) ===")
    for k in ("val", "test"):
        m = res[k]; t = m["trades"]
        print(f"{k:4s} ret={m['total_return']:+.2%} sharpe={m['sharpe']:.2f} mdd={m['max_drawdown']:.2%} "
              f"avg USD exposure={m['avg_exposure']:.0%} | round trips={t['round_trips']} win={t['win_rate']:.0%} "
              f"best={t['best_trade_pct']:.2f}% worst={t['worst_trade_pct']:.2f}% sum={t['sum_trade_pct']:.2f}% | actions={m['action_counts']}")
        m = res[k + "_sampled"]; t = m["trades"]
        print(f"     sampled-actions: ret={m['total_return']:+.2%} sharpe={m['sharpe']:.2f} mdd={m['max_drawdown']:.2%} | "
              f"round trips={t['round_trips']} win={t['win_rate']:.0%} sum={t['sum_trade_pct']:.2f}%")
    for k, m in res["benchmarks_test"].items():
        print(f"BM {k:22s} ret={m['total_return']:+.2%} sharpe={m['sharpe']:.2f} mdd={m['max_drawdown']:.2%}")
    s = res["significance_test"]["buy_hold_usd"]
    print(f"vs buy&hold USD: Sharpe diff {s['sharpe_diff']:+.2f} (95% CI {s['sharpe_diff_ci_low']:+.2f}..{s['sharpe_diff_ci_high']:+.2f}), "
          f"p={s['p_value_bootstrap']:.2f}")


if __name__ == "__main__":
    main()
