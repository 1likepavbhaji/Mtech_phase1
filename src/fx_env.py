"""
Single-asset, long-only trading environment following Chen et al. (2025), for USD/INR.

Actions   0 = hold, 1 = buy ONE unit (unit_usd dollars) if cash allows, 2 = sell ALL
State     [P(up), P(down)]  (only when forecast signals are given)
          + cash ratio, holdings ratio, unrealised P&L %, average-price ratio        (position part, Table I)
          + price vs MA20, price vs MA60, MA5-MA20 gap, 20-day relative volatility  (market part, z-scored)
Reward    reward="chen" (Table III):
              -0.02 every day (time cost)
              buy : +0.5 if price > MA20 (with trend) else -2.0 (counter-trend);  invalid buy  -0.1
              sell: profit  -> +10 + 50 * pnl%     loss -> -2 - 10 * |pnl%|;     invalid sell -0.1
              hold: unrealised loss -> -5 * (pnl%)^2 per day
              clipped to [-15, +30]
          pnl% is in PERCENT units (0.6 = 0.6 %), which is what makes the paper's clip range [-15, 30] bite;
          the paper writes "-2 - 10 x pnl%" for losses - read as -2 - 10 x |pnl%| (a loss must be penalised).
          reward="logret": 100 * log growth of the portfolio (risk-neutral alternative, for ablation)
Costs     (both 0 in the paper; switch on for realism)
          cost  : fraction of traded value per buy / sell (default 0.02 % ~ NSE currency futures all-in)
          carry : annual cost of holding USD instead of INR (INR-USD interest gap / futures premium, default 2 %)
Timing    decide at the close of day t at price p_t; position earns p_t -> p_t+1.
"""
import numpy as np


class FXEnv:
    def __init__(self, prices, rets_next, mkt_feats, trend_up, signals=None, init_cash=1_000_000.0,
                 unit_usd=1000.0, cost=0.0002, carry=0.02, ep_len=None, reward="chen", seed=0):
        self.P = np.asarray(prices, dtype=np.float64)
        self.P1 = self.P * (1 + np.asarray(rets_next, dtype=np.float64))
        self.M = np.asarray(mkt_feats, dtype=np.float32)
        self.trend = np.asarray(trend_up, dtype=bool)
        self.S = None if signals is None else np.asarray(signals, dtype=np.float32)
        self.T = len(self.P)
        self.init, self.unit, self.cost, self.carry_d = init_cash, unit_usd, cost, carry / 252
        self.ep_len, self.reward_kind = ep_len, reward
        self.rng = np.random.default_rng(seed)
        self.obs_dim = (0 if self.S is None else self.S.shape[1]) + 4 + self.M.shape[1]
        self.act_dim = 3

    def reset(self, start=None):
        if start is None:
            start = int(self.rng.integers(0, self.T - self.ep_len)) if (self.ep_len and self.T > self.ep_len + 1) else 0
        self.t, self.end = start, (min(self.T, start + self.ep_len) if self.ep_len else self.T)
        self.cash, self.units, self.basis = self.init, 0.0, 0.0     # basis = INR paid incl. buy costs
        self.trades = []
        return self._obs()

    def _obs(self):
        p = self.P[self.t]
        avg = self.basis / self.units if self.units else p
        pos = [self.cash / self.init, self.units * p / self.init,
               (p / avg - 1) * 100 if self.units else 0.0, (p - avg) / p * 100 if self.units else 0.0]
        parts = ([] if self.S is None else [self.S[self.t]]) + [np.array(pos, np.float32), self.M[self.t]]
        return np.concatenate(parts).astype(np.float32)

    def step(self, action):
        a = int(action)
        p = self.P[self.t]
        v_old = self.cash + self.units * p
        r, traded, pnl_trade = -0.02, 0.0, None
        if a == 1:
            amt = self.unit * p
            fee = amt * self.cost
            if self.cash >= amt + fee:
                self.cash -= amt + fee; self.units += self.unit; self.basis += amt + fee; traded = amt
                r += 0.5 if self.trend[self.t] else -2.0
            else:
                r -= 0.1
        elif a == 2:
            if self.units > 0:
                amt = self.units * p
                fee = amt * self.cost
                pnl_trade = ((amt - fee) / self.basis - 1) * 100            # percent, net of both costs
                self.cash += amt - fee; traded = amt
                self.trades.append(pnl_trade)
                r += (10 + 50 * pnl_trade) if pnl_trade > 0 else (-2 - 10 * abs(pnl_trade))
                self.units, self.basis = 0.0, 0.0
            else:
                r -= 0.1
        self.cash -= self.units * p * self.carry_d                           # cost of holding USD overnight
        p1 = self.P1[self.t]
        v_new = self.cash + self.units * p1
        growth = max(v_new / v_old, 1e-6)
        if self.reward_kind == "chen":
            if self.units > 0:
                u = (self.units * p1 / self.basis - 1) * 100
                if u < 0:
                    r -= 5 * u * u
            r = float(np.clip(r, -15, 30))
        else:
            r = float(100 * np.log(growth))
        usd_w = self.units * p1 / v_new if v_new > 0 else 0.0
        info = dict(net_return=growth - 1, turnover=traded / v_old, weights=np.array([usd_w, 1 - usd_w]),
                    value=v_new, action=a, units=self.units, trade_pnl=pnl_trade)
        self.t += 1
        done = self.t >= self.end
        return (None if done else self._obs()), r, done, info
