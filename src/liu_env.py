"""
SP500TradingEnv of Liu et al. (2025), Sec. II-B.

Actions   0 = hold, 1 = buy (one unit of the index, only when flat), 2 = sell (only when long)
Reward    r_t = p_t - p_buy - c * p_t   on a sell,   0 otherwise          (index POINTS, as in the paper)
          reward="pct": the same trade P&L in percent of p_buy (scale-free alternative)
          reward="mtm": percent change of the account every week (holding a rising position is rewarded; not in the paper)
Asset     Asset_t = b_t + 1{position} * (p_t - p_buy),  b_0 = price on the first day of the episode
          (b_0 is not given in the paper; = the index level makes one unit a 100 % invested position)
State     [forecast signal] + z-scored indicators (s_* columns) + position flag
          (the paper lists only indicators; without the flag the agent cannot know whether a sell is valid)
Episodes  run from the first to the last row of the data ("Episodes terminate at the end of the dataset").
Timing    act at the close of week t at p_t; the position earns p_t -> p_t+1.
"""
import numpy as np


class LiuEnv:
    def __init__(self, prices, rets_next, feats, signals=None, cost=0.001, reward="points", seed=0, **_):
        self.P = np.asarray(prices, dtype=np.float64)
        self.P1 = self.P * (1 + np.asarray(rets_next, dtype=np.float64))
        self.F = np.asarray(feats, dtype=np.float32)
        self.S = None if signals is None else np.asarray(signals, dtype=np.float32).reshape(len(self.P), -1)
        self.T, self.c, self.reward_kind = len(self.P), cost, reward
        self.obs_dim = (0 if self.S is None else self.S.shape[1]) + self.F.shape[1] + 1
        self.act_dim = 3

    def reset(self, start=None):
        self.t, self.pos, self.p_buy = 0, 0, 0.0
        self.b = float(self.P[0])
        self.trades = []
        return self._obs()

    def _obs(self):
        parts = ([] if self.S is None else [self.S[self.t]]) + [self.F[self.t], np.array([float(self.pos)], np.float32)]
        return np.concatenate(parts).astype(np.float32)

    def _asset(self, p):
        return self.b + (p - self.p_buy if self.pos else 0.0)

    def step(self, action):
        a, p = int(action), self.P[self.t]
        a0 = self._asset(p)
        r, traded, pnl = 0.0, 0.0, None
        if a == 1 and not self.pos:
            self.pos, self.p_buy, traded = 1, p, p
        elif a == 2 and self.pos:
            gain = p - self.p_buy - self.c * p
            pnl = gain / self.p_buy * 100
            r = gain if self.reward_kind == "points" else pnl
            self.b += gain
            self.trades.append(pnl)
            self.pos, self.p_buy, traded = 0, 0.0, p
        p1 = self.P1[self.t]
        a1 = self._asset(p1)
        if self.reward_kind == "mtm":
            # mark-to-market: percent change of the account this week (sell cost included), every step
            r = (a1 / a0 - 1) * 100
        w = (p1 / a1) if (self.pos and a1 > 0) else 0.0
        info = dict(net_return=a1 / a0 - 1, turnover=traded / a0, weights=np.array([w, 1 - w]), value=a1,
                    action=a, units=self.pos, trade_pnl=pnl)
        self.t += 1
        done = self.t >= self.T
        return (None if done else self._obs()), float(r), done, info


class LiuSegEnv(LiuEnv):
    """LiuEnv over separate blocks of weeks (e.g. odd months only).  seg_end[t] = True on the last week of a block:
    there an open position is sold and no new one is opened, so the agent is flat over the gap to the next block
    and never earns (or is rewarded for) a return that belongs to the other set of weeks.  The cash is rebased to one
    unit of the index at the start of every block, so one unit is never more than the account (no hidden leverage
    over a 14-year span)."""

    def __init__(self, prices, rets_next, feats, signals=None, cost=0.001, reward="points", seed=0, seg_end=None, **kw):
        super().__init__(prices, rets_next, feats, signals, cost, reward, seed, **kw)
        self.seg_end = np.zeros(self.T, bool) if seg_end is None else np.asarray(seg_end, bool)

    def step(self, action):
        end = bool(self.seg_end[self.t])
        if end:
            action = 2 if self.pos else 0
        out = super().step(action)
        if end and self.t < self.T:
            # flat here, so rebase the cash to one unit of the index at the start of the next block: holding one unit
            # then means being fully invested again (returns are compounded as ratios, so nothing else changes)
            self.b = float(self.P[self.t])
        return out
