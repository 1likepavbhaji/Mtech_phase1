"""
Sanity check: does a forecaster's P(up) carry TRADABLE information on USD/INR?  (no RL involved)

Rule (long-only, like the agent): hold USD when P(up) > hi, go to cash when P(up) < lo, otherwise keep the
current position.  The position decided at day t's close earns the t -> t+1 return.
If no (hi, lo) rule beats buy & hold USD, an RL agent fed the same signal is unlikely to either.

    python -m src.rule_check                                  # every outputs/forecast/fx/*/signals.csv
    python -m src.rule_check --signals outputs/forecast/fx/qlstm_macro/signals.csv --cost 0.0002 --carry 0.02

Thresholds are chosen on VALIDATION (Sharpe); the test column for that choice is the honest number.
Output: printed table + outputs/rule_check_fx.csv
"""
import argparse
import glob

import numpy as np
import pandas as pd

from . import config as C
from .common import add_split_args, get_split
from .metrics import perf, significance

GRID = [(0.50, 0.50), (0.55, 0.45), (0.60, 0.40), (0.65, 0.35), (0.70, 0.30), (0.60, 0.50), (0.70, 0.50)]


def positions(p, hi, lo, start=1.0):
    pos, cur = np.empty(len(p)), start
    for t, x in enumerate(p):
        if x > hi:
            cur = 1.0
        elif x < lo:
            cur = 0.0
        pos[t] = cur
    return pos


def net_returns(pos, R, cost, carry):
    prev = np.concatenate([[0.0], pos[:-1]])
    return pos * R - pos * carry / 252 - cost * np.abs(pos - prev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(C.PROC / "fx_features.csv"))
    ap.add_argument("--signals", nargs="*", default=None)
    ap.add_argument("--cost", type=float, default=0.0002)
    ap.add_argument("--carry", type=float, default=0.02)
    ap.add_argument("--group", default="fx", help="forecast group folder: fx or fx_twd")
    add_split_args(ap)
    a = ap.parse_args()

    df = pd.read_csv(a.features, index_col=0, parse_dates=True)
    df, a_end, b_end = get_split(df, a)
    R = df[[c for c in df.columns if c.startswith("tgt_")][0]].values
    files = a.signals or sorted(glob.glob(str(C.OUT / "forecast" / a.group / "*" / "signals.csv")))
    va, te = slice(a_end, b_end), slice(b_end, None)
    print(f"val {df.index[a_end].date()} -> {df.index[b_end - 1].date()} | test {df.index[b_end].date()} -> "
          f"{df.index[-1].date()} | cost={a.cost:.4%} carry={a.carry:.2%}/yr\n")

    rows = []
    bh = {k: net_returns(np.ones(len(R[s])), R[s], a.cost, a.carry) for k, s in (("val", va), ("test", te))}
    for k in ("val", "test"):
        m = perf(bh[k])
        print(f"BUY & HOLD USD  {k:4s} ret={m['total_return']:+.2%} sharpe={m['sharpe']:.2f} mdd={m['max_drawdown']:.2%}")
    print()

    for f in files:
        name = f.replace("\\", "/").split("/")[-2]
        sig = pd.read_csv(f, index_col=0, parse_dates=True).reindex(df.index)
        col = [c for c in sig.columns if c.startswith("pup_")]
        if not col:
            continue
        p = sig[col[0]].values
        if np.isnan(p[a_end:]).any():
            print(f"[skip] {name}: signals do not cover val/test")
            continue
        print(f"--- {name}  (test P(up): mean {np.nanmean(p[te]):.2f}, 10-90% {np.nanpercentile(p[te], 10):.2f}"
              f"..{np.nanpercentile(p[te], 90):.2f})")
        res = []
        for hi, lo in GRID:
            out = {"signals": name, "hi": hi, "lo": lo}
            for k, s in (("val", va), ("test", te)):
                pos = positions(p[s], hi, lo)
                r = net_returns(pos, R[s], a.cost, a.carry)
                m = perf(r)
                out.update({f"{k}_ret": m["total_return"], f"{k}_sharpe": float(np.nan_to_num(m["sharpe"])),
                            f"{k}_mdd": m["max_drawdown"], f"{k}_in_usd": pos.mean(),
                            f"{k}_switches": int(np.abs(np.diff(pos)).sum())})
                if k == "test":
                    out["test_p_vs_bh"] = significance(r, bh["test"])["p_value_bootstrap"]
            res.append(out)
        best = max(res, key=lambda o: o["val_sharpe"])
        for o in res:
            mark = "  <- chosen on val" if o is best else ""
            print(f"  hi={o['hi']:.2f} lo={o['lo']:.2f} | val ret={o['val_ret']:+.2%} sh={o['val_sharpe']:5.2f} | "
                  f"test ret={o['test_ret']:+.2%} sh={o['test_sharpe']:5.2f} mdd={o['test_mdd']:.2%} "
                  f"inUSD={o['test_in_usd']:.0%} switches={o['test_switches']:3d} p_vs_BH={o['test_p_vs_bh']:.2f}{mark}")
            o["chosen_on_val"] = o is best
        rows += res
        print()
    pd.DataFrame(rows).to_csv(C.OUT / f"rule_check_{a.group}.csv", index=False)
    print(f"[OK] {C.OUT / f'rule_check_{a.group}.csv'}")


if __name__ == "__main__":
    main()
