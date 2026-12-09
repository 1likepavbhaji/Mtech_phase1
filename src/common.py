import random

import numpy as np
import pandas as pd
import torch

from . import config as C


def set_seed(s=C.SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def load_features(path=None):
    path = path or (C.PROC / "features.csv")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    tgt = [c for c in df.columns if c.startswith("tgt_")]
    inp = [c for c in df.columns if c not in tgt]
    return df, inp, tgt


def split_idx(n, train=0.70, val=0.15):
    a, b = int(n * train), int(n * (train + val))
    return a, b          # train = [0,a) val = [a,b) test = [b,n)


def add_split_args(ap):
    ap.add_argument("--val-start", default=None, help="YYYY-MM-DD; with --test-start replaces the 70/15/15 split")
    ap.add_argument("--test-start", default=None, help="YYYY-MM-DD")
    ap.add_argument("--test-end", default=None, help="YYYY-MM-DD; rows after it are ignored")


def get_split(df, a):
    """Apply date split args.  Returns (df truncated at --test-end, a_end, b_end):
    train = [0,a_end)  val = [a_end,b_end)  test = [b_end,len(df))"""
    if a.test_end:
        df = df.loc[:a.test_end]
    if bool(a.val_start) != bool(a.test_start):
        raise SystemExit("give both --val-start and --test-start (or neither)")
    if a.val_start:
        a_end = int(df.index.searchsorted(pd.Timestamp(a.val_start)))
        b_end = int(df.index.searchsorted(pd.Timestamp(a.test_start)))
        if not 0 < a_end < b_end < len(df):
            raise SystemExit(f"bad split dates: train={a_end} rows, val={b_end - a_end}, test={len(df) - b_end}")
    else:
        a_end, b_end = split_idx(len(df))
    return df, a_end, b_end


def zscore_fit(X, a):
    mu, sd = X[:a].mean(0), X[:a].std(0) + 1e-8
    return mu, sd


def zscore_apply(X, mu, sd, clip=5.0):
    return np.clip((X - mu) / sd, -clip, clip)


def forward_returns(R1, h):
    """h-day forward simple return from next-day returns R1 (n, A):  fwd[t] = close[t+h]/close[t] - 1.
    Rows whose window runs past the end of the data are NaN."""
    n = len(R1)
    cs = np.vstack([np.zeros((1, R1.shape[1])), np.cumsum(np.log1p(R1), axis=0)])
    fwd = np.full(R1.shape, np.nan)
    if n - h + 1 > 0:
        fwd[:n - h + 1] = np.expm1(cs[h:] - cs[:-h])
    return fwd


def paper_labels(fwd, thr):
    """Chen et al. (2025) labels: 1 = rise > thr, 0 = fall > thr, NaN = small move (excluded)."""
    lab = np.full(fwd.shape, np.nan)
    lab[fwd > thr] = 1.0
    lab[fwd < -thr] = 0.0
    return lab


def within_labels(R1, h, thr):
    """'within h days' reading of Chen et al. Table I: 1 if close[t+k]/close[t]-1 > thr for some k in 1..h,
    0 if < -thr for some k; if both happen, the barrier touched FIRST decides; NaN = neither (or window past end)."""
    n, A = R1.shape
    cs = np.vstack([np.zeros((1, A)), np.cumsum(np.log1p(R1), axis=0)])     # cs[t] = log close[t] / close[0]
    lab = np.full((n, A), np.nan)
    up, dn = np.log1p(thr), np.log1p(-thr)
    for t in range(n - h + 1):
        path = cs[t + 1:t + h + 1] - cs[t]                                    # (h, A): log close[t+k]/close[t]
        for j in range(A):
            hu, hd = np.flatnonzero(path[:, j] > up), np.flatnonzero(path[:, j] < dn)
            if len(hu) and (not len(hd) or hu[0] < hd[0]):
                lab[t, j] = 1.0
            elif len(hd):
                lab[t, j] = 0.0
    return lab


def make_windows(X, Y, lookback):
    """sample i uses rows [i-lookback+1 .. i] and predicts Y[i].  returns (N,L,F),(N,A), row index of target"""
    N = len(X) - lookback + 1
    xs = np.stack([X[i:i + lookback] for i in range(N)])
    rows = np.arange(lookback - 1, len(X))
    return xs.astype(np.float32), Y[rows].astype(np.float32), rows
