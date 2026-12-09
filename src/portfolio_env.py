"""
Multi-asset portfolio environment (5 stocks + cash), long-only, no leverage.

action  : unconstrained vector of n_assets+1 logits  ->  softmax -> target weights
reward  : 100 * log(1 + portfolio_return - transaction_cost)  -  dd_penalty * 100 * (new drawdown increase)
timing  : at the CLOSE of day t you observe obs[t] and choose weights; they earn the return close(t)->close(t+1)
costs   : cost_rate * sum|w_target - w_drifted| over the stock legs (default 0.10 % per unit traded;
          a rough all-in figure for Indian delivery trades: brokerage + STT + stamp duty + GST + slippage)
"""
import numpy as np


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class PortfolioEnv:
    def __init__(self, obs_feats, rets_next, cost=0.001, ep_len=None, dd_penalty=0.5,
                 cash_rate_annual=0.0, seed=0, init_value=1_000_000.0):
        self.X, self.R = obs_feats.astype(np.float32), rets_next.astype(np.float64)
        self.T, self.A = self.R.shape
        self.cost, self.ep_len, self.dd_pen = cost, ep_len, dd_penalty
        self.cash_daily = (1 + cash_rate_annual) ** (1 / 252) - 1
        self.rng = np.random.default_rng(seed)
        self.init_value = init_value
        self.obs_dim = self.X.shape[1] + self.A + 1
        self.act_dim = self.A + 1

    def reset(self, start=None):
        if start is None:
            if self.ep_len and self.T > self.ep_len + 1:
                start = int(self.rng.integers(0, self.T - self.ep_len))
            else:
                start = 0
        self.t = start
        self.end = min(self.T, start + self.ep_len) if self.ep_len else self.T
        self.w = np.zeros(self.A + 1); self.w[-1] = 1.0       # start in cash
        self.value, self.peak = 1.0, 1.0
        return self._obs()

    def _obs(self):
        return np.concatenate([self.X[self.t], self.w]).astype(np.float32)

    def step(self, logits):
        w = softmax(np.asarray(logits, dtype=np.float64))
        turnover = np.abs(w[:-1] - self.w[:-1]).sum()
        cost = self.cost * turnover
        r = self.R[self.t]
        gross = float(w[:-1] @ r + w[-1] * self.cash_daily)
        growth = max(1.0 + gross - cost, 1e-6)
        dd_prev = 1 - self.value / self.peak
        self.value *= growth
        self.peak = max(self.peak, self.value)
        dd_new = 1 - self.value / self.peak
        reward = 100.0 * np.log(growth) - self.dd_pen * 100.0 * max(0.0, dd_new - dd_prev)
        drift = np.concatenate([w[:-1] * (1 + r), [w[-1] * (1 + self.cash_daily)]])
        self.w = drift / drift.sum()
        info = dict(net_return=growth - 1.0, turnover=turnover, cost=cost, weights=w, value=self.value * self.init_value)
        self.t += 1
        done = self.t >= self.end
        return (None if done else self._obs()), float(reward), done, info
