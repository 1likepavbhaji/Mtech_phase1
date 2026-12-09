"""
Train a forecaster (classical LSTM or QLSTM) and export signals for the RL stage.

    python -m src.train_forecast --model lstm
    python -m src.train_forecast --model qlstm --encoding angle_ry
    python -m src.train_forecast --model qlstm --encoding dense_angle --tag q_dense

Two targets (--target):
    next   next-day return of every stock (regression) + P(next-day up)          [original mode]
    paper  Chen et al. (2025): label = up if the h-day return > +thr, down if < -thr, small moves EXCLUDED.
           Binary classification with class-weighted cross-entropy. Defaults: h=5, thr=1.2 %, lookback=4.

Outputs -> outputs/forecast/<tag>/{metrics.json, signals.csv, model.pt}
signals.csv has, for every stock:
    next  : pred_<STK> = predicted next-day return,   pup_<STK> = P(up)
    paper : pred_<STK> = P(up) - P(down) = 2*P(up)-1,  pup_<STK> = P(up)   (paper's bullish / bearish probs)
Inputs (--inputs, paper target only for "paper"):
    all    every column of features.csv (66) -> one model predicts all 5 stocks at once
    paper  small per-stock set, closer to Chen et al. and much less prone to over-fitting:
           that stock's 6 price features + 6 key macro features + a one-hot stock id (17 inputs).
           ONE SHARED (pooled) model is trained on all 5 stocks -> 5x more training samples.
Default tag: lstm / qlstm_<enc>, + "_paper" (paper target), + "_small" (--inputs paper).
NOTE: signals on the TRAIN rows are in-sample (the model has seen those targets); the RL stage is trained on them
as in the base paper, but all reported results must come from the held-out test period.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from . import config as C
from .common import (add_split_args, forward_returns, within_labels, get_split, load_features, make_windows, paper_labels,
                     set_seed, zscore_apply, zscore_fit)
from .qlstm import Forecaster

# --inputs paper: per-stock price features (stationary versions of the paper's OHLC / MA5 / MA10) + key macro
SMALL_STOCK = ["ret1", "ret5", "sma10", "sma20", "vol20", "rsi14"]
SMALL_MACRO = ["m_india_vix", "m_usdinr_ret5", "m_nifty_ret1", "m_nifty_ret20", "m_y10_chg5", "m_brent_ret5"]


def metrics(pred, y):
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    mae = float(np.mean(np.abs(pred - y)))
    da = float(np.mean(np.sign(pred) == np.sign(y)))
    ic = float(np.nanmean([np.corrcoef(pred[:, j], y[:, j])[0, 1] for j in range(y.shape[1])]))
    return dict(rmse=rmse, mae=mae, directional_acc=da, ic=ic,
                zero_rmse=float(np.sqrt(np.mean(y ** 2))), zero_mae=float(np.mean(np.abs(y))),
                pred_std=float(pred.std()), actual_std=float(y.std()))


def cls_metrics(p, lab, fwd):
    """Classification metrics on the labelled (big-move) samples, pooled over stocks.
    p, lab, fwd: (N, A).  lab NaN = excluded small move."""
    m = ~np.isnan(lab)
    y, q = lab[m], p[m]
    hit = (q > 0.5) == (y == 1)
    up = float(y.mean()) if len(y) else float("nan")
    tpr = float(np.mean(q[y == 1] > 0.5)) if (y == 1).any() else float("nan")
    tnr = float(np.mean(q[y == 0] <= 0.5)) if (y == 0).any() else float("nan")
    try:
        auc = float(roc_auc_score(y, q))
    except ValueError:
        auc = float("nan")
    ics = []
    for j in range(p.shape[1]):          # rank-free IC of P(up) vs the actual h-day return, on ALL rows
        ok = ~np.isnan(fwd[:, j])
        if ok.sum() > 2 and p[ok, j].std() > 0:
            ics.append(np.corrcoef(p[ok, j], fwd[ok, j])[0, 1])
    return dict(accuracy=float(hit.mean()) if len(y) else float("nan"),
                majority_acc=max(up, 1 - up), balanced_acc=0.5 * (tpr + tnr), auc=auc,
                ic=float(np.mean(ics)) if ics else float("nan"),
                n_labelled=int(m.sum()), frac_up=up, frac_excluded=float(1 - m.mean()),
                pred_up_rate=float(np.mean(q > 0.5)) if len(q) else float("nan"))


@torch.no_grad()
def predict(model, X, dev, bs=256):
    """returns (regression output, classification LOGITS)"""
    model.eval()
    R, Cl = [], []
    for i in range(0, len(X), bs):
        r, c = model(torch.from_numpy(X[i:i + bs]).to(dev))
        R.append(r.cpu().numpy()); Cl.append(c.cpu().numpy())
    return np.concatenate(R), np.concatenate(Cl)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(C.PROC / "features.csv"))
    ap.add_argument("--model", choices=["lstm", "qlstm"], default="lstm")
    ap.add_argument("--target", choices=["next", "paper"], default="next",
                    help="next = next-day return; paper = +/-thr move within --horizon days (Chen et al.)")
    ap.add_argument("--horizon", type=int, default=5, help="paper mode: days ahead")
    ap.add_argument("--threshold", type=float, default=0.012, help="paper mode: move size (0.012 = 1.2%%)")
    ap.add_argument("--label", choices=["end", "within"], default="end",
                    help="paper mode: end = move measured AT day h (Chen's formula); within = barrier touched at ANY "
                         "day 1..h (Chen's Table I wording; first touch wins)")
    ap.add_argument("--inputs", choices=["all", "paper"], default="all",
                    help="paper = 17 per-stock inputs + one shared model over the 5 stocks (needs --target paper)")
    ap.add_argument("--input-prefix", nargs="*", default=None,
                    help="only use input columns starting with these prefixes, e.g. px_ m_ (USD/INR experiment)")
    ap.add_argument("--optim", choices=["adamw", "rmsprop"], default="adamw", help="rmsprop = Chen et al.")
    ap.add_argument("--encoding", default="angle_ry")
    ap.add_argument("--backend", default="default.qubit", help="torch = fast exact PyTorch statevector simulator")
    ap.add_argument("--lookback", type=int, default=None, help="default 10 (next) / 4 (paper, as in Chen et al.)")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--select", choices=["best", "last"], default="best",
                    help="best = epoch with lowest val loss; last = final epoch (fixed-epoch training as in Chen et al.; "
                         "use when the validation set is too small for reliable early stopping)")
    ap.add_argument("--cls-weight", type=float, default=0.3, help="next mode: weight of the P(up) loss")
    ap.add_argument("--device", default=None, help="cpu / cuda (QLSTM simulation is faster on cpu)")
    ap.add_argument("--max-batches", type=int, default=0, help="debug: cap batches per epoch")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    add_split_args(ap)
    a = ap.parse_args()
    paper = a.target == "paper"
    pooled = a.inputs == "paper"
    if pooled and not paper:
        ap.error("--inputs paper requires --target paper")
    if a.lookback is None:
        a.lookback = 4 if paper else 10

    set_seed(a.seed)
    tag = a.tag or ((a.model if a.model == "lstm" else f"qlstm_{a.encoding}")
                    + ("_paper" if paper else "") + ("_small" if pooled else ""))
    out = C.OUT / "forecast" / tag
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device or ("cuda" if (a.model == "lstm" and torch.cuda.is_available()) else "cpu"))

    df, inp, tgt = load_features(a.features)
    if a.input_prefix:
        inp = [c for c in inp if c.startswith(tuple(a.input_prefix))]
        print(f"inputs ({len(inp)}): {inp}")
    df, a_end, b_end = get_split(df, a)
    print(f"train {df.index[0].date()} -> {df.index[a_end - 1].date()} | val -> {df.index[b_end - 1].date()} | "
          f"test {df.index[b_end].date()} -> {df.index[-1].date()}")
    X, Y = df[inp].values.astype(np.float64), df[tgt].values.astype(np.float64)
    mu, sd = zscore_fit(X, a_end)
    Xs = zscore_apply(X, mu, sd)
    A = len(tgt)
    stocks = [t.replace("tgt_", "") for t in tgt]

    if pooled:      # one input block per stock: its own features + shared macro + one-hot stock id
        macro = [c for c in SMALL_MACRO if c in inp]
        blocks = []
        for j, s in enumerate(stocks):
            cols = [inp.index(f"{s}_{f}") for f in SMALL_STOCK] + [inp.index(c) for c in macro]
            onehot = np.zeros((len(Xs), A)); onehot[:, j] = 1.0
            blocks.append(np.hstack([Xs[:, cols], onehot]))
        in_dim, n_out = blocks[0].shape[1], 1
        print(f"inputs=paper (pooled): {len(SMALL_STOCK)} stock + {len(macro)} macro {macro} + {A} stock-id = {in_dim}")
    else:
        in_dim, n_out = len(inp), A

    if paper:
        fwd = forward_returns(Y, a.horizon)
        lab = within_labels(Y, a.horizon, a.threshold) if a.label == "within" else paper_labels(fwd, a.threshold)
        if pooled:
            xs_list = [make_windows(B, lab, a.lookback)[0] for B in blocks]
            _, ys, rows = make_windows(blocks[0], lab, a.lookback)
        else:
            xs, ys, rows = make_windows(Xs, lab, a.lookback)
        fwd_w = fwd[rows]
        # purge: a label's h-day window must not reach into the next split
        tr = rows <= a_end - a.horizon
        va = (rows >= a_end) & (rows <= b_end - a.horizon)
        te = rows >= b_end
        ytr = ys[tr]
        n_up, n_dn = np.nansum(ytr == 1, axis=0), np.nansum(ytr == 0, axis=0)
        pw = [n_dn.sum() / max(n_up.sum(), 1)] if pooled else n_dn / np.maximum(n_up, 1)
        pos_w = torch.tensor(pw, dtype=torch.float32, device=dev)
        print(f"paper target: +/-{a.threshold:.2%} within {a.horizon} days | train labelled up/down per stock = "
              f"{n_up.astype(int).tolist()} / {n_dn.astype(int).tolist()}  (excluded small moves: "
              f"{np.isnan(ytr).mean():.0%})")
    else:
        ymu, ysd = Y[:a_end].mean(0), Y[:a_end].std(0)
        Ys = (Y - ymu) / ysd
        xs, ys, rows = make_windows(Xs, Ys, a.lookback)
        _, yraw, _ = make_windows(Xs, Y, a.lookback)
        tr, va, te = rows < a_end, (rows >= a_end) & (rows < b_end), rows >= b_end
    print(f"samples train/val/test = {tr.sum()}/{va.sum()}/{te.sum()}  features={len(inp)} assets={len(tgt)} "
          f"lookback={a.lookback} device={dev}")

    model = Forecaster(in_dim, n_out, a.hidden, a.model == "qlstm", a.qubits, a.depth, a.encoding, a.backend).to(dev)
    qp, cp = model.n_params()
    print(f"model={tag}  quantum params={qp}  classical params={cp}")
    opt = (torch.optim.RMSprop(model.parameters(), lr=a.lr) if a.optim == "rmsprop"
           else torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

    if pooled:      # stack the 5 stocks into one training set; drop samples with no label (small moves)
        Xp = np.concatenate([xs_list[j][tr] for j in range(A)])
        Yp = np.concatenate([ys[tr, j:j + 1] for j in range(A)])
        keep = ~np.isnan(Yp[:, 0])
        Xtr, Ytr = torch.from_numpy(Xp[keep]), torch.from_numpy(Yp[keep])
        print(f"pooled training samples (labelled) = {len(Xtr)}")
    else:
        Xtr, Ytr = torch.from_numpy(xs[tr]), torch.from_numpy(ys[tr])

    def predict_all(sel):
        """(regression out or None, classification logits (N_sel, A)) for the rows selected by mask `sel`"""
        if pooled:
            return None, np.stack([predict(model, xs_list[j][sel], dev)[1][:, 0] for j in range(A)], axis=1)
        return predict(model, xs[sel], dev)

    if paper:
        def loss_fn(r, c, y):
            m = ~torch.isnan(y)
            bce = F.binary_cross_entropy_with_logits(c, torch.nan_to_num(y), pos_weight=pos_w, reduction="none")
            return (bce * m).sum() / m.sum().clamp(min=1)
    else:
        thr = torch.tensor(-ymu / ysd, dtype=torch.float32, device=dev)   # standardised value of a 0% return

        def loss_fn(r, c, y):
            return F.huber_loss(r, y, delta=1.0) + a.cls_weight * F.binary_cross_entropy_with_logits(c, (y > thr).float())

    def val_loss():
        r, c = predict_all(va)
        c, y = torch.from_numpy(c).to(dev), torch.from_numpy(ys[va]).to(dev)
        if paper:
            return float(loss_fn(None, c, y))
        return float(F.huber_loss(torch.from_numpy(r).to(dev), y, delta=1.0))

    best, best_state, bad, hist = 1e9, None, 0, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); model.train()
        perm = torch.randperm(len(Xtr)); tl = []
        for bi, i in enumerate(range(0, len(perm), a.batch)):
            if a.max_batches and bi >= a.max_batches:
                break
            idx = perm[i:i + a.batch]
            r, c = model(Xtr[idx].to(dev))
            loss = loss_fn(r, c, Ytr[idx].to(dev))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl.append(loss.item())
        vloss = val_loss()
        sched.step(vloss); hist.append((ep, float(np.mean(tl)), vloss))
        print(f"ep {ep:03d} train {np.mean(tl):.4f} val {vloss:.4f}  ({time.time() - t0:.1f}s)")
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience and a.select == "best":
                print("early stop"); break
    if a.select == "best":
        model.load_state_dict(best_state)
    else:
        print(f"keeping the final epoch ({ep})")

    R, Cl = predict_all(np.ones(len(rows), bool))
    P = sigmoid(Cl)
    res = {"tag": tag, "target": a.target, "args": vars(a), "quantum_params": qp, "classical_params": cp}
    for name, m in (("train", tr), ("val", va), ("test", te)):
        if paper:
            res[name] = cls_metrics(P[m], ys[m], fwd_w[m])
        elif name != "train":
            pred_raw_m = R[m] * ysd + ymu
            res[name] = metrics(pred_raw_m, yraw[m])
            res[name]["train_mean_rmse"] = float(np.sqrt(np.mean((ymu - yraw[m]) ** 2)))
    show = ("train", "val", "test") if paper else ("val", "test")
    print(json.dumps({k: res[k] for k in show}, indent=1))
    if paper:
        t = res["test"]
        print(f"TEST accuracy={t['accuracy']:.3f} vs majority-class={t['majority_acc']:.3f} | "
              f"balanced={t['balanced_acc']:.3f} AUC={t['auc']:.3f} IC={t['ic']:.3f}")

    sig = pd.DataFrame(index=df.index[rows])
    for j, t in enumerate(tgt):
        s = t.replace("tgt_", "")
        sig[f"pred_{s}"] = (2 * P[:, j] - 1) if paper else (R[:, j] * ysd[j] + ymu[j])
        sig[f"pup_{s}"] = P[:, j]
    sig.index.name = "date"
    sig.to_csv(out / "signals.csv")
    json.dump(res, open(out / "metrics.json", "w"), indent=2)
    pd.DataFrame(hist, columns=["epoch", "train", "val"]).to_csv(out / "history.csv", index=False)
    torch.save(model.state_dict(), out / "model.pt")
    print("saved ->", out)


if __name__ == "__main__":
    main()
