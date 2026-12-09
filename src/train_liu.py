"""
Replication of Liu et al. (2025), arXiv 2507.12835 - classical A3C vs Quantum A3C, with / without LSTM signals,
weekly S&P 500 + macro, plus the Random baseline (Table II).

    python -m src.train_liu --agent qa3c --signals outputs/forecast/liu/lstm/signals.csv --tag qa3c_lstm
    python -m src.train_liu --agent random --tag random
    python -m src.train_liu --summary                     # Table II style comparison of everything run

Protocols
    paper  : the agent is trained AND evaluated on Jan 2022 - Apr 2024 (the paper names no train/test split;
             "episodes terminate at the end of the dataset" and the trained policy "is executed once" on that same
             environment -> in-sample).  z-scores over that period.
    honest : train 2012-2019, validation 2020-2021 (logging only), test Jan 2022 - Apr 2024 (out of sample).
    custom : dates from --train / --val / --test (START:END); z-scores from the training period.  Without --val,
             the last 52 training weeks are used for logging only.  Example:
             --protocol custom --train 2012-01-01:2022-12-31 --test 2023-01-01:2025-11-30
    months : from --months-start to the end of the data, odd months (Jan, Mar, ...) for training and even months
             for testing.  Every month is its own block: the agent is forced flat on the last week of a month, so
             it never holds a position over the gap into the other set (LiuSegEnv).  One episode = all training
             months in order.  Buy & hold is also flat over the gaps.  Use without --signals (see the report).
Architecture: --arch liu (separate actor / critic circuits, as in the paper) or liu_shared (one circuit, or one
hidden layer for a3c, shared by both heads).
Hyper-parameters: paper states 8 qubits, depth 2, Ry/Rz + CNOT, gamma 0.9, 3000 episodes, loss without entropy.
The rest is taken from the MorvanZhou pytorch-A3C code whose names the paper uses (MAX_EP, UPDATE_GLOBAL_ITER):
UPDATE_GLOBAL_ITER = 5, lr = 1e-4, 128-unit tanh layers, actions SAMPLED from pi also when evaluating.
Data deviation: HY spread BAMLH0A0HYM2 -> Baa-10Y spread BAA10Y (FRED keeps only 3 years of the ICE series).
Not stated anywhere: trade cost c (we use 0.1 %), workers (8), initial cash (= index level), LSTM lookback.
Metrics are annualised with 52 weeks; `sharpe_x252` shows the Sharpe a daily-default tool (quantstats on weekly
data with periods=252) would print, to check the paper's numbers.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from . import config as C
from .a3c import evaluate_policy, train_a3c
from .agents import count_params
from .common import set_seed
from .liu_env import LiuEnv, LiuSegEnv
from .metrics import perf, significance

S_COLS = ["s_sp500", "s_vix", "s_fedfunds", "s_dgs2", "s_dgs10", "s_credit"]
PAPER = ("2022-01-01", "2024-04-30")
HONEST = dict(train=("2012-01-01", "2019-12-31"), val=("2020-01-01", "2021-12-31"), test=PAPER)
W = 52
OUT = C.OUT / "rl" / "liu"


def stationary_state(df):
    """--state stationary: the six state columns become trend-free versions of the same series (same count, so the
    parameter counts do not change).  The default 'levels' state follows Liu et al.: raw index level, VIX, rates and
    spread, which in every later test period lie far outside their training range (fed funds 0-2.5 % in 2012-2021,
    4-5.5 % in 2023-2025).  Every value uses only data up to that week (trailing windows), so nothing leaks.
        s_sp500    4-week S&P 500 return (%)
        s_vix      log(VIX / its 52-week mean)
        s_fedfunds 12-week change of the fed funds rate (points)
        s_dgs2     4-week change of the 2-year yield
        s_dgs10    log(S&P 500 / its 52-week mean), i.e. distance from the trend
        s_credit   credit spread minus its 52-week mean
    """
    df = df.copy()
    sp, vix = df["s_sp500"], df["s_vix"]
    ff, d2, cr = df["s_fedfunds"], df["s_dgs2"], df["s_credit"]
    df["s_sp500"] = 100 * sp.pct_change(4)
    df["s_vix"] = np.log(vix / vix.rolling(52).mean())
    df["s_fedfunds"] = ff.diff(12)
    df["s_dgs2"] = d2.diff(4)
    df["s_dgs10"] = np.log(sp / sp.rolling(52).mean())
    df["s_credit"] = cr - cr.rolling(52).mean()
    return df


def trade_stats(t):
    t = np.asarray(t, float)
    if not len(t):
        return dict(round_trips=0, win_rate=float("nan"), avg_trade_pct=float("nan"))
    return dict(round_trips=int(len(t)), win_rate=float(np.mean(t > 0)), avg_trade_pct=float(t.mean()))


def metrics(r, tn, w, dates, trades):
    m = perf(r, tn, weights=w, dates=dates, periods=W)
    m["sharpe_x252"] = float(np.nan_to_num(m["sharpe"]) * np.sqrt(252 / W))
    m["trades"] = trade_stats(trades)
    return m


def run_random(env, seed):
    rng = np.random.default_rng(seed)
    env.reset(); done, rs, tns, ws = False, [], [], []
    while not done:
        _, _, done, info = env.step(int(rng.integers(3)))
        rs.append(info["net_return"]); tns.append(info["turnover"]); ws.append(info["weights"])
    return np.array(rs), np.array(tns), np.array(ws)


def summary():
    rows = {}
    for p in sorted(OUT.glob("*/metrics.json")):
        m = json.load(open(p))
        for proto in ("eval_sampled", "eval_greedy"):
            if proto in m:
                e = m[proto]
                rows[f"{p.parent.name} [{proto[5:]}]"] = {
                    "protocol": m["args"]["protocol"], "Time in Market (%)": 100 * e["time_in_market"],
                    "Cumulative Return (%)": 100 * e["total_return"], "CAGR (%)": 100 * e["cagr"],
                    "Sharpe": e["sharpe"], "Sharpe (x252, as a daily tool)": e["sharpe_x252"],
                    "Sortino": e["sortino"], "Max Drawdown (%)": 100 * e["max_drawdown"],
                    "Longest DD (days)": e["longest_dd_days"], "Volatility ann. (%)": 100 * e["ann_vol"],
                    "Calmar": e["calmar"], "Profit Factor": e["profit_factor"], "Trades": e["trades"]["round_trips"],
                    "p vs B&H": m.get("p_vs_buy_hold", float("nan"))}
        if "buy_hold" in m:
            b = m["buy_hold"]
            rows[f"BUY & HOLD ({m['args']['protocol']})"] = {
                "protocol": m["args"]["protocol"], "Time in Market (%)": 100.0, "Cumulative Return (%)": 100 * b["total_return"],
                "CAGR (%)": 100 * b["cagr"], "Sharpe": b["sharpe"], "Sharpe (x252, as a daily tool)": b["sharpe_x252"],
                "Sortino": b["sortino"], "Max Drawdown (%)": 100 * b["max_drawdown"],
                "Longest DD (days)": b["longest_dd_days"], "Volatility ann. (%)": 100 * b["ann_vol"],
                "Calmar": b["calmar"], "Profit Factor": b["profit_factor"], "Trades": 1}
    if not rows:
        print("no Liu runs yet"); return
    t = pd.DataFrame(rows).T
    t.to_csv(C.OUT / "summary_liu.csv")
    pd.set_option("display.width", 250)
    for proto in ("paper", "honest"):
        s = t[t["protocol"] == proto].drop(columns="protocol")
        if len(s):
            print(f"\n=== Liu et al. Table II style - protocol: {proto} ===")
            print(s.astype(float).round(2).T.to_string())
    # seed spread: one row per (agent, LSTM yes/no, protocol), statistics over all seeds that were run
    rec = []
    for p in sorted(OUT.glob("*/metrics.json")):
        m = json.load(open(p)); g = m["args"]; e = m["eval_sampled"]
        sig = "" if g["signals"] == "none" else (" + QLSTM" if "qlstm" in g["signals"].lower() else " + LSTM")
        enc_study = "_enc_" in p.parent.name
        extra = ("" if g["agent"] != "qa3c" or (g.get("encoding", "angle_ry") == "angle_ry" and not enc_study)
                 else f" [{g['encoding']}]") \
            + ("" if g.get("episodes", 3000) == 3000 or g["agent"] == "random" else f" [{g['episodes']} ep]") \
            + ("" if g["agent"] != "a3c" or g.get("hidden", 128) == 128 else f" [hidden {g['hidden']}]") \
            + ("" if g["agent"] != "qa3c" or g.get("qubits", 8) == 8 else f" [{g['qubits']} qubits]")
        rec.append(dict(config=f"{g['agent'].upper()}{sig}{extra}",
                        protocol=g["protocol"], seed=g["seed"], ret=100 * e["total_return"], sharpe=e["sharpe"],
                        mdd=100 * e["max_drawdown"], trades=e["trades"]["round_trips"],
                        win=100 * (e["trades"]["win_rate"] if e["trades"]["round_trips"] else np.nan),
                        beats_bh=e["total_return"] > m["buy_hold"]["total_return"]))
    r = pd.DataFrame(rec)
    if len(r):
        agg = r.groupby(["protocol", "config"]).agg(
            seeds=("seed", "count"), ret_mean=("ret", "mean"), ret_min=("ret", "min"), ret_max=("ret", "max"),
            sharpe_mean=("sharpe", "mean"), mdd_mean=("mdd", "mean"), trades_mean=("trades", "mean"),
            win_mean=("win", "mean"), seeds_beating_bh=("beats_bh", "sum"))
        agg.to_csv(C.OUT / "summary_liu_seeds.csv")
        print("\n=== ACROSS SEEDS (sampled actions; returns in %; buy & hold = "
              f"{100 * json.load(open(next(OUT.glob('*/metrics.json'))))['buy_hold']['total_return']:.1f} %) ===")
        print(agg.round(2).to_string())
    print("\nLiu et al. (paper, Table II): QA3C+LSTM 30.13 % / Sharpe 4.01 / MDD -3.78 % / 54 trades; "
          "QA3C 15.7 % / 1.77; A3C 14.9 % / 1.74; A3C+LSTM 11.5 % / 1.38; Random 8.57 % / 1.30")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(C.PROC / "liu_sp500_weekly.csv"))
    ap.add_argument("--signals", default="none", help="signals.csv of the LSTM (pred_SP500 = next-week return)")
    ap.add_argument("--agent", choices=["a3c", "qa3c", "random"], default="qa3c")
    ap.add_argument("--protocol", choices=["paper", "honest", "custom", "months"], default="paper")
    ap.add_argument("--months-start", default="2012-01-01", help="months protocol: first date")
    ap.add_argument("--arch", choices=["liu", "liu_shared"], default="liu")
    ap.add_argument("--state", choices=["levels", "stationary"], default="levels",
                    help="levels = raw macro levels as in Liu et al.; stationary = changes / distance from trend")
    ap.add_argument("--train", default=None, help="custom protocol: START:END")
    ap.add_argument("--val", default=None, help="custom protocol: START:END (logging only)")
    ap.add_argument("--test", default=None, help="custom protocol: START:END")
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--encoding", default="angle_ry")
    ap.add_argument("--backend", default="default.qubit", help="torch = fast exact PyTorch statevector simulator")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--n-steps", type=int, default=5, help="UPDATE_GLOBAL_ITER")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--entropy", type=float, default=0.0)
    ap.add_argument("--cost", type=float, default=0.001)
    ap.add_argument("--reward", choices=["points", "pct", "mtm"], default="points",
                    help="mtm = weekly percent change of the account (mark-to-market), so holding a rising position is rewarded")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--random-seeds", type=int, default=200)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()

    set_seed(a.seed); torch.set_num_threads(1)
    tag = a.tag or f"{a.agent}_{'nolstm' if a.signals == 'none' else 'lstm'}_{a.protocol}"
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.features, index_col=0, parse_dates=True)
    if a.state == "stationary":
        df = stationary_state(df)
    if a.signals != "none":
        sig = pd.read_csv(a.signals, index_col=0, parse_dates=True).reindex(df.index)
        df["sig"] = sig[[c for c in sig.columns if c.startswith("pred_")][0]]

    rng = (lambda k: df.loc[k[0]:k[1]])
    if a.protocol == "paper":
        tr = va = te = rng(PAPER)
        fit = tr
    elif a.protocol == "months":
        d = df.loc[a.months_start:]
        tr, te = d[d.index.month % 2 == 1], d[d.index.month % 2 == 0]
        va = tr.loc[tr.index[-1] - pd.Timedelta(days=365):]
        fit = tr
    elif a.protocol == "custom":
        if not (a.train and a.test):
            raise SystemExit("--protocol custom needs --train START:END and --test START:END")
        tr, te = rng(a.train.split(":")), rng(a.test.split(":"))
        va = rng(a.val.split(":")) if a.val else tr.iloc[-52:]
        if tr.index[-1] >= te.index[0]:
            raise SystemExit("training period must end before the test period starts")
        fit = tr
    else:
        tr, va, te = rng(HONEST["train"]), rng(HONEST["val"]), rng(HONEST["test"])
        fit = tr
    cols = S_COLS + (["sig"] if a.signals != "none" else [])
    if fit[cols].isna().any().any() or te[cols].isna().any().any():
        raise SystemExit("missing feature / signal values in the training or test period")
    mu, sd = fit[cols].mean(), fit[cols].std() + 1e-12

    def seg_end_of(d):
        m = d.index.month.values
        e = np.ones(len(d), bool)
        e[:-1] = m[1:] != m[:-1]
        return e

    Env = LiuSegEnv if a.protocol == "months" else LiuEnv

    def env_kw(d, seed=0):
        Z = ((d[cols] - mu) / sd).clip(-5, 5)
        kw = dict(prices=d["raw_close"].values, rets_next=d["tgt_SP500"].values, feats=Z[S_COLS].values,
                  signals=Z[["sig"]].values if a.signals != "none" else None, cost=a.cost, reward=a.reward, seed=seed)
        if a.protocol == "months":
            kw["seg_end"] = seg_end_of(d)
        return kw

    print(f"protocol={a.protocol} | train {tr.index[0].date()} -> {tr.index[-1].date()} ({len(tr)} wks) | "
          f"test {te.index[0].date()} -> {te.index[-1].date()} ({len(te)} wks) | agent={a.agent} signals={a.signals != 'none'}")
    res = {"tag": tag, "args": vars(a)}
    test_env = Env(**env_kw(te))
    if a.agent == "random":
        runs = [run_random(Env(**env_kw(te)), a.seed + k) for k in range(a.random_seeds)]
        e0 = Env(**env_kw(te)); r, tn, w = run_random(e0, a.seed)
        res["eval_sampled"] = metrics(r, tn, w, te.index, e0.trades)
        tots = np.array([np.prod(1 + x[0]) - 1 for x in runs])
        res["random_distribution"] = dict(n=len(runs), mean=float(tots.mean()), p5=float(np.quantile(tots, 0.05)),
                                          p50=float(np.median(tots)), p95=float(np.quantile(tots, 0.95)))
        q = 0
    else:
        agent_kw = dict(kind=a.agent, hidden=a.hidden, n_qubits=a.qubits, depth=a.depth, encoding=a.encoding,
                        backend=a.backend, discrete=True, arch=a.arch)
        val_env = Env(**env_kw(va))
        fn = lambda r: float(np.nan_to_num(perf(r, periods=W)["sharpe"]))
        model, st = train_a3c(agent_kw, env_kw(tr), val_env, fn, workers=a.workers, episodes=a.episodes,
                              n_steps=a.n_steps, lr=a.lr, gamma=a.gamma, beta=a.entropy, eval_every=a.eval_every,
                              seed=a.seed, env_cls=Env, select="last")
        q, c = count_params(model)
        res.update(quantum_params=q, classical_params=c)
        for mode, det in (("eval_greedy", True), ("eval_sampled", False)):
            torch.manual_seed(a.seed)
            env = Env(**env_kw(te))
            r, tn, w, infos = evaluate_policy(model, env, deterministic=det, return_infos=True)
            res[mode] = metrics(r, tn, w, te.index, env.trades)
            res[mode]["actions"] = {k: int(sum(i["action"] == j for i in infos)) for j, k in enumerate(("hold", "buy", "sell"))}
            if mode == "eval_sampled":
                pd.DataFrame({"date": te.index, "net_return": r, "action": [i["action"] for i in infos],
                              "in_market": [i["units"] for i in infos]}).to_csv(out / "eval_actions.csv", index=False)
        pd.DataFrame(st["evals"], columns=["episode", "val_sharpe"]).to_csv(out / "train_log.csv", index=False)
        pd.DataFrame({"episode_return": st["returns"]}).to_csv(out / "episode_returns.csv", index=False)
        torch.save(model.state_dict(), out / "model.pt")
        r = res["eval_sampled"]
    bh = te["tgt_SP500"].values.copy()
    if a.protocol == "months":
        bh[seg_end_of(te)] = 0.0          # buy & hold is also flat over the gaps between test months
    res["buy_hold"] = perf(bh, dates=te.index, periods=W)
    res["buy_hold"]["sharpe_x252"] = float(res["buy_hold"]["sharpe"] * np.sqrt(252 / W))
    r_s = pd.read_csv(out / "eval_actions.csv")["net_return"].values if a.agent != "random" else run_random(Env(**env_kw(te)), a.seed)[0]
    res["p_vs_buy_hold"] = significance(r_s, bh, periods=W)["p_value_bootstrap"]
    json.dump(res, open(out / "metrics.json", "w"), indent=2)

    print(f"\n=== {tag} (quantum params={res.get('quantum_params', 0)}, classical params={res.get('classical_params', 0)}) ===")
    for mode in ("eval_greedy", "eval_sampled"):
        if mode in res:
            m = res[mode]
            print(f"{mode:13s} return={m['total_return']:+.2%} CAGR={m['cagr']:+.2%} sharpe={m['sharpe']:.2f} "
                  f"(x252: {m['sharpe_x252']:.2f}) mdd={m['max_drawdown']:.2%} time in market={m['time_in_market']:.0%} "
                  f"trades={m['trades']['round_trips']} win={m['trades']['win_rate']:.0%}")
    if "random_distribution" in res:
        d = res["random_distribution"]
        print(f"random over {d['n']} seeds: mean {d['mean']:+.2%}, 5-95% {d['p5']:+.2%} .. {d['p95']:+.2%}")
    b = res["buy_hold"]
    print(f"BUY & HOLD    return={b['total_return']:+.2%} sharpe={b['sharpe']:.2f} mdd={b['max_drawdown']:.2%} | "
          f"agent (sampled) vs B&H bootstrap p={res['p_vs_buy_hold']:.2f}")


if __name__ == "__main__":
    main()
