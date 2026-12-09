"""
Performance metrics, covering both base papers.

perf()          all metrics from DAILY net returns (+ optional turnover, portfolio weights, dates)
                 - core           : total_return, cagr, ann_vol, sharpe, sortino, max_drawdown, calmar, final_value_inr
                 - Liu et al. T.II: time_in_market, smart_sharpe, smart_sortino, longest_dd_days, gain_pain,
                                    profit_factor, payoff_ratio, tail_ratio, omega, ulcer_index, recovery_factor,
                                    serenity_index, win_month
                 - Chen et al. T.IV (adapted to a daily-rebalanced portfolio, see below): n_trades, win_rate,
                                    best_day, worst_day
significance()  agent vs benchmark: paired t-test on daily returns + bootstrap CI of the Sharpe difference
bench_returns() daily return series of the benchmarks (equal weight, buy & hold, NIFTY)

Definitions follow the `quantstats` library (which Liu et al.'s table is produced with):
    gain_pain  = sum(r) / |sum(r<0)|          profit_factor = omega(0) = sum(r>0) / |sum(r<0)|
    payoff     = mean(r>0) / |mean(r<0)|      tail_ratio    = |95th pct / 5th pct|
    ulcer      = sqrt(mean(drawdown^2))       recovery      = |sum(r)| / |max drawdown|
    serenity   = sum(r) / (ulcer * pitfall),  pitfall = -CVaR95(drawdown series) / std(r)
    smart_*    = ratio / autocorrelation penalty (Lo 2002 style, as in quantstats)
Trades: our agent re-weights every day, so a "trade" = a day whose turnover exceeds TRADE_THRESHOLD of the
portfolio; win rate / best / worst are per DAY (not per round-trip as in Chen et al.).
"""
import numpy as np
import pandas as pd
from scipy import stats

TRADE_THRESHOLD = 0.01      # rebalance of >1% of the portfolio counts as a trade
EXPOSURE_THRESHOLD = 0.05   # "in the market" = more than 5% invested in stocks


def _div(a, b):
    return float(a / b) if b not in (0, 0.0) and np.isfinite(b) else float("nan")


def _autocorr_penalty(r):
    n = len(r)
    if n < 3 or np.std(r) == 0:
        return 1.0
    rho = [np.corrcoef(r[:-k], r[k:])[0, 1] for k in range(1, min(n - 1, 21))]   # first 20 lags
    s = sum(((n - k) / n) * c for k, c in enumerate(rho, start=1) if np.isfinite(c))
    return float(np.sqrt(max(1 + 2 * s, 1e-6)))


def perf(daily_ret, turnover=None, rf_annual=0.0, init=1_000_000.0, weights=None, dates=None, periods=252):
    """periods = return observations per year (252 daily, 52 weekly)"""
    r = np.nan_to_num(np.asarray(daily_ret, dtype=float))
    n = len(r)
    eq = np.cumprod(1 + r)
    tot = eq[-1] - 1
    cagr = eq[-1] ** (periods / n) - 1 if n else 0.0
    sd = r.std(ddof=1) if n > 1 else 0.0
    ex = r - rf_annual / periods
    sharpe = _div(ex.mean(), sd) * np.sqrt(periods)
    dn = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    sortino = _div(ex.mean(), dn) * np.sqrt(periods)
    pen = _autocorr_penalty(ex)

    curve = np.concatenate([[1.0], eq])                 # include the starting value
    dd = (curve / np.maximum.accumulate(curve) - 1)[1:]
    mdd = float(dd.min())

    # longest drawdown: from the last peak to recovery (or to the end), calendar days if dates are given
    longest, i = 0, 0
    d_idx = pd.DatetimeIndex(dates) if dates is not None else None
    while i < n:
        if dd[i] < 0:
            j = i
            while j + 1 < n and dd[j + 1] < 0:
                j += 1
            if d_idx is not None:
                start = d_idx[i - 1] if i > 0 else d_idx[i]
                end = d_idx[j + 1] if j + 1 < n else d_idx[j]
                length = (end - start).days
            else:
                length = j - i + 1
            longest = max(longest, length)
            i = j + 1
        else:
            i += 1

    pos, neg = r[r > 0], r[r < 0]
    ulcer = float(np.sqrt(np.mean(dd ** 2)))
    q5 = np.quantile(dd, 0.05)
    cvar_dd = dd[dd <= q5].mean() if (dd <= q5).any() else 0.0
    pitfall = _div(-cvar_dd, sd)
    nz = r[r != 0]

    out = dict(
        total_return=float(tot), cagr=float(cagr), ann_vol=float(sd * np.sqrt(periods)),
        sharpe=float(sharpe), sortino=float(sortino),
        smart_sharpe=float(sharpe / pen), smart_sortino=float(sortino / pen),
        max_drawdown=mdd, longest_dd_days=int(longest),
        calmar=_div(cagr, abs(mdd)) if mdd < 0 else float("nan"),
        gain_pain=_div(r.sum(), abs(neg.sum())), profit_factor=_div(pos.sum(), abs(neg.sum())),
        omega=_div(pos.sum(), abs(neg.sum())),
        payoff_ratio=_div(pos.mean() if len(pos) else 0.0, abs(neg.mean()) if len(neg) else 0.0),
        tail_ratio=_div(abs(np.percentile(r, 95)), abs(np.percentile(r, 5))) if n else float("nan"),
        ulcer_index=ulcer, recovery_factor=_div(abs(r.sum()), abs(mdd)),
        serenity_index=_div(r.sum(), ulcer * pitfall) if np.isfinite(pitfall) else float("nan"),
        win_rate=float(np.mean(nz > 0)) if len(nz) else float("nan"),
        best_day=float(r.max()) if n else float("nan"), worst_day=float(r.min()) if n else float("nan"),
        final_value_inr=float(init * eq[-1]), days=int(n),
    )
    if d_idx is not None:
        m = (1 + pd.Series(r, index=d_idx)).resample("ME").prod() - 1
        out["win_month"] = float(np.mean(m > 0)) if len(m) else float("nan")
    if weights is not None:
        inv = 1 - np.asarray(weights, dtype=float)[:, -1]          # last column = cash
        out["time_in_market"] = float(np.mean(inv > EXPOSURE_THRESHOLD))
        out["avg_exposure"] = float(np.mean(inv))
    else:
        out["time_in_market"] = float(np.mean(r != 0)) if n else float("nan")   # quantstats definition
    if turnover is not None:
        tn = np.asarray(turnover, dtype=float)
        out["n_trades"] = int(np.sum(tn > TRADE_THRESHOLD))
        out["avg_daily_turnover"] = float(np.mean(tn))
        out["annual_turnover"] = float(np.mean(tn) * periods)
    return out


def significance(r_agent, r_bench, n_boot=2000, seed=0, periods=252):
    """Paired tests of agent vs benchmark on the same days."""
    a, b = np.nan_to_num(np.asarray(r_agent, float)), np.nan_to_num(np.asarray(r_bench, float))
    t, p = stats.ttest_rel(a, b)

    def sh(x):
        s = x.std(ddof=1)
        return x.mean() / s * np.sqrt(periods) if s > 0 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = np.array([sh(a[k]) - sh(b[k]) for k in idx])
    p_boot = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return dict(mean_daily_excess=float((a - b).mean()), t_stat=float(t), p_value_ttest=float(p),
                sharpe_diff=float(sh(a) - sh(b)), sharpe_diff_ci_low=float(np.percentile(diffs, 2.5)),
                sharpe_diff_ci_high=float(np.percentile(diffs, 97.5)), p_value_bootstrap=float(min(p_boot, 1.0)))


def bench_returns(R, names, nifty_next=None, cost=0.001):
    """Benchmark daily returns over the rows of R (T, A next-day stock returns).
    returns {name: (daily_returns, turnover or None)}"""
    T, A = R.shape
    out = {}
    w = np.ones(A) / A; held = np.zeros(A); rets, tn = [], []
    for r in R:                                   # equal weight, rebalanced daily (pays costs)
        t = np.abs(w - held).sum(); rets.append(w @ r - cost * t); tn.append(t)
        held = w * (1 + r) / (1 + w @ r)
    out["equal_weight_daily_rebal"] = (np.array(rets), np.array(tn))
    vals = np.cumprod(1 + R, axis=0).mean(1)      # equal weight, buy & hold (one entry cost)
    br = np.diff(np.concatenate([[1.0], vals])) / np.concatenate([[1.0], vals[:-1]])
    br[0] -= cost
    out["equal_weight_buy_hold"] = (br, None)
    for j, s in enumerate(names):
        out[f"buy_hold_{s}"] = (R[:, j], None)
    if nifty_next is not None:
        out["nifty50_buy_hold"] = (np.nan_to_num(np.asarray(nifty_next, float)), None)
    return out
