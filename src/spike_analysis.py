"""
Can the forecasters capture large moves ("spikes")?  Analysis only, no training.

    python -m src.spike_analysis

For each forecaster, on its own test period (weeks it never saw in training):
  * big weeks   = |weekly return| > 2 x the weekly standard deviation of its training period (and, for more
                  cases, the top 10 % of |return| in the test period)
  * direction accuracy on big / normal / all weeks, against always predicting a rise
  * spread of the forecasts against the spread of the realised returns
  * does the forecast size grow with the move size (correlation of |forecast| with |return|)?
  * weeks after a VIX spike (VIX in the top 10 % of its training period)
Outputs -> outputs/analysis/lstm_spikes/{spikes.csv, spikes.json, spikes.png, spikes.pdf}
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

FORECASTERS = [  # label, forecaster folder, features file
    ("LSTM, test Jan 2022 to Apr 2024", "liu/lstm", "liu_sp500_weekly.csv"),
    ("QLSTM, test Jan 2022 to Apr 2024", "liu/qlstm", "liu_sp500_weekly.csv"),
    ("LSTM retrained to 2021, test 2023 to Nov 2025", "liu/lstm_to2022", "liu_sp500_weekly_ext.csv"),
]
OUT = C.OUT / "analysis" / "lstm_spikes"


def acc(f, r):
    return float(np.mean(np.sign(f) == np.sign(r))) if len(r) else float("nan")


def analyse(label, fc, feats):
    m = json.load(open(C.OUT / "forecast" / fc / "metrics.json"))["args"]
    df = pd.read_csv(C.PROC / feats, index_col=0, parse_dates=True)
    sig = pd.read_csv(C.OUT / "forecast" / fc / "signals.csv", index_col=0, parse_dates=True)["pred_SP500"]
    train = df.loc[:pd.Timestamp(m["val_start"]) - pd.Timedelta(days=1)]
    test = df.loc[m["test_start"]:m.get("test_end") or None]
    test = test.loc[test.index.intersection(sig.index)]
    r, f = test["tgt_SP500"].values, sig.reindex(test.index).values
    sd_tr = float(train["tgt_SP500"].std())
    big2 = np.abs(r) > 2 * sd_tr
    big10 = np.abs(r) >= np.quantile(np.abs(r), 0.9)
    vix_hi = test["s_vix"].values >= np.quantile(train["s_vix"].values, 0.9)
    res = dict(forecaster=label, weeks=len(r), train_weekly_sd_pct=100 * sd_tr,
               big2_weeks=int(big2.sum()), big10_weeks=int(big10.sum()),
               acc_all=acc(f, r), acc_big2=acc(f[big2], r[big2]), acc_big10=acc(f[big10], r[big10]),
               acc_normal=acc(f[~big10], r[~big10]),
               always_up_all=float(np.mean(r > 0)), always_up_big10=float(np.mean(r[big10] > 0)),
               forecast_sd_pct=100 * float(np.std(f)), realised_sd_pct=100 * float(np.std(r)),
               spread_ratio=float(np.std(f) / np.std(r)),
               max_abs_forecast_pct=100 * float(np.max(np.abs(f))), max_abs_return_pct=100 * float(np.max(np.abs(r))),
               corr=float(np.corrcoef(f, r)[0, 1]), corr_size=float(np.corrcoef(np.abs(f), np.abs(r))[0, 1]),
               share_positive_forecasts=float(np.mean(f > 0)),
               vix_spike_weeks=int(vix_hi.sum()),
               acc_after_vix_spike=acc(f[vix_hi], r[vix_hi]) if vix_hi.any() else float("nan"))
    return res, test.index, r, f, big10, 2 * sd_tr


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, plots = [], []
    for label, fc, feats in FORECASTERS:
        if not (C.OUT / "forecast" / fc / "signals.csv").exists():
            print("skip (not found):", fc); continue
        res, idx, r, f, big, thr = analyse(label, fc, feats)
        rows.append(res); plots.append((label, idx, r, f, big, thr))
        print(f"\n{label}: {res['weeks']} test weeks, big weeks (>2 sd) {res['big2_weeks']}, top-10% weeks {res['big10_weeks']}")
        print(f"  direction accuracy  all {res['acc_all']:.1%} (always-up {res['always_up_all']:.1%}) | "
              f"top-10% weeks {res['acc_big10']:.1%} (always-up {res['always_up_big10']:.1%}) | "
              f">2 sd weeks {res['acc_big2']:.1%} | normal weeks {res['acc_normal']:.1%}")
        print(f"  forecast spread {res['forecast_sd_pct']:.2f}% vs realised {res['realised_sd_pct']:.2f}% "
              f"(ratio {res['spread_ratio']:.2f}); largest |forecast| {res['max_abs_forecast_pct']:.2f}% vs largest "
              f"|move| {res['max_abs_return_pct']:.2f}%")
        print(f"  corr(forecast, return) {res['corr']:+.3f} | corr(|forecast|, |return|) {res['corr_size']:+.3f} | "
              f"forecasts > 0: {res['share_positive_forecasts']:.0%} | after VIX spike ({res['vix_spike_weeks']} wks) "
              f"accuracy {res['acc_after_vix_spike']:.1%}")
    pd.DataFrame(rows).to_csv(OUT / "spikes.csv", index=False)
    json.dump(rows, open(OUT / "spikes.json", "w"), indent=2)

    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, axes = plt.subplots(len(plots), 1, figsize=(10, 3.0 * len(plots)), squeeze=False)
    for ax, (label, idx, r, f, big, thr) in zip(axes[:, 0], plots):
        ax.bar(idx, 100 * r, width=5, color=np.where(big, "#c0392b", "#b8c2d6"), label="Realised next-week return")
        ax.plot(idx, 100 * f, color="#1f3a7a", lw=1.8, label="Forecast")
        for y in (100 * thr, -100 * thr):
            ax.axhline(y, color="#c0392b", lw=0.8, ls="--")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(label, fontsize=10); ax.set_ylabel("Weekly return (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.text(0.5, 0.005, "Red bars: the 10% largest weekly moves; dashed lines: 2 standard deviations of the training period",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "spikes.png", dpi=160); fig.savefig(OUT / "spikes.pdf")
    print("\nsaved ->", OUT)


if __name__ == "__main__":
    main()
