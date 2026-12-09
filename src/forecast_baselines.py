"""
Non-neural forecasting baselines on the SAME split.

    python -m src.forecast_baselines                    # next-day return: zero, train-mean, Ridge, MLP
    python -m src.forecast_baselines --target paper     # +/-1.2% within 5 days: majority class, logistic regression
-> outputs/forecast/baselines.json  /  baselines_paper.json
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor

from . import config as C
from .common import add_split_args, forward_returns, get_split, load_features, paper_labels, zscore_apply, zscore_fit
from .train_forecast import cls_metrics, metrics


def run_next(Xs, Y, a_end, b_end):
    ymu = Y[:a_end].mean(0)
    res = {}
    for split, sl in (("val", slice(a_end, b_end)), ("test", slice(b_end, None))):
        y = Y[sl]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # IC of a constant prediction is undefined
            r = {"zero": metrics(np.zeros_like(y) + 1e-12, y), "train_mean": metrics(np.tile(ymu, (len(y), 1)), y)}
        for name, mdl in (("ridge", Ridge(alpha=100.0)),
                          ("mlp", MLPRegressor(hidden_layer_sizes=(32,), alpha=1e-2, max_iter=300, early_stopping=True, random_state=C.SEED))):
            mdl.fit(Xs[:a_end], Y[:a_end] * 100)
            r[name] = metrics(mdl.predict(Xs[sl]) / 100, y)
        res[split] = r
        print(split)
        for k, v in r.items():
            print(f"  {k:10s} rmse={v['rmse']:.5f} mae={v['mae']:.5f} dir={v['directional_acc']:.3f} ic={v['ic']:.3f}")
    return res


def run_paper(Xs, Y, a_end, b_end, h, thr):
    fwd = forward_returns(Y, h)
    lab = paper_labels(fwd, thr)
    n, A = lab.shape
    rows = np.arange(n)
    masks = {"train": rows <= a_end - h, "val": (rows >= a_end) & (rows <= b_end - h), "test": rows >= b_end}
    P_maj, P_log = np.zeros((n, A)), np.zeros((n, A))
    for j in range(A):                               # one model per stock, trained on labelled TRAIN rows only
        m = masks["train"] & ~np.isnan(lab[:, j])
        P_maj[:, j] = lab[m, j].mean()
        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000)
        clf.fit(Xs[m], lab[m, j])
        P_log[:, j] = clf.predict_proba(Xs)[:, 1]
    res = {}
    print(f"paper target: +/-{thr:.2%} within {h} days")
    for split in ("val", "test"):
        m = masks[split]
        r = {"majority_class": cls_metrics(P_maj[m], lab[m], fwd[m]),
             "logistic": cls_metrics(P_log[m], lab[m], fwd[m])}
        res[split] = r
        print(split)
        for k, v in r.items():
            print(f"  {k:15s} acc={v['accuracy']:.3f} (majority {v['majority_acc']:.3f}) "
                  f"bal_acc={v['balanced_acc']:.3f} auc={v['auc']:.3f} ic={v['ic']:.3f} n={v['n_labelled']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(C.PROC / "features.csv"))
    ap.add_argument("--target", choices=["next", "paper"], default="next")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.012)
    ap.add_argument("--out", default=None, help="output json path (default outputs/forecast/baselines[_paper].json)")
    ap.add_argument("--input-prefix", nargs="*", default=None, help="only inputs starting with these prefixes")
    add_split_args(ap)
    a = ap.parse_args()
    df, inp, tgt = load_features(a.features)
    if a.input_prefix:
        inp = [c for c in inp if c.startswith(tuple(a.input_prefix))]
    df, a_end, b_end = get_split(df, a)
    X, Y = df[inp].values, df[tgt].values
    Xs = zscore_apply(X, *zscore_fit(X, a_end))
    if a.target == "paper":
        res, fname = run_paper(Xs, Y, a_end, b_end, a.horizon, a.threshold), "baselines_paper.json"
    else:
        res, fname = run_next(Xs, Y, a_end, b_end), "baselines.json"
    path = Path(a.out) if a.out else C.OUT / "forecast" / fname
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(path, "w"), indent=2)


if __name__ == "__main__":
    main()
