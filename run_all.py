"""
One-command experiment runner (cross-platform).

    python run_all.py --stage data          # download + build features
    python run_all.py --stage forecast      # baselines + LSTM + QLSTM x 5 encodings
    python run_all.py --stage rl            # A3C/QA3C with and without forecasts (+ encoding ablation)
    python run_all.py --stage all
Add --quick for a fast smoke run (few epochs/episodes).
Add --synthetic to use the fake data (code test only).
"""
import argparse
import subprocess
import sys

ENC = ["angle_ry", "dense_angle", "iqp", "amplitude", "reuploading"]


def run(*args):
    cmd = [sys.executable, "-m", *args]
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["data", "forecast", "rl", "compare", "all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--target", choices=["paper", "next"], default="paper",
                    help="forecast target: paper = +/-1.2%% within 5 days (Chen et al.), next = next-day return")
    a = ap.parse_args()
    tg = ["--target", a.target] + (["--inputs", "paper"] if a.target == "paper" else [])
    sfx = "_paper_small" if a.target == "paper" else ""
    feats = ["--features", "data/processed/features_synth.csv"] if a.synthetic else []
    ep_f = ["--epochs", "3"] if a.quick else ["--epochs", "40"]
    ep_r = ["--episodes", "8", "--eval-every", "4", "--ep-len", "60"] if a.quick else ["--episodes", "400"]

    if a.stage in ("data", "all"):
        if a.synthetic:
            run("src.make_synthetic")
            run("src.build_features", "--raw-dir", "data/raw_synth", "--out", "data/processed/features_synth.csv")
        else:
            run("src.download_data")
            run("src.build_features")
    if a.stage in ("forecast", "all"):
        run("src.forecast_baselines", *tg, *feats)
        run("src.train_forecast", "--model", "lstm", *tg, *ep_f, *feats)
        for e in ENC:
            run("src.train_forecast", "--model", "qlstm", "--encoding", e, *tg, *ep_f, *feats)
    if a.stage in ("rl", "all"):
        sig = "outputs/forecast/{}" + sfx + "/signals.csv"
        run("src.train_rl", "--agent", "a3c", "--signals", "none", "--tag", "a3c_noforecast", *ep_r, *feats)
        run("src.train_rl", "--agent", "a3c", "--signals", sig.format("lstm"), "--tag", "a3c_lstm", *ep_r, *feats)
        run("src.train_rl", "--agent", "qa3c", "--encoding", "angle_ry", "--signals", "none",
            "--tag", "qa3c_angle_noforecast", *ep_r, *feats)
        run("src.train_rl", "--agent", "qa3c", "--encoding", "angle_ry", "--signals", sig.format("lstm"),
            "--tag", "qa3c_angle_lstm", *ep_r, *feats)
        for e in ENC:   # full hybrid with matching encodings in QLSTM and QA3C
            run("src.train_rl", "--agent", "qa3c", "--encoding", e, "--signals", sig.format(f"qlstm_{e}"),
                "--tag", f"qa3c_{e}_qlstm_{e}", *ep_r, *feats)
    if a.stage in ("compare", "rl", "all", "forecast"):
        run("src.compare")


if __name__ == "__main__":
    main()
