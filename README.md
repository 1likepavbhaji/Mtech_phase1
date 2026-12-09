# Multi-Asset QLSTM + QA3C for the Indian Market (NIFTY 50 top-5)

Adapts the two base papers
* Chen et al., *Quantum-Enhanced Forecasting for DRL in Algorithmic Trading* (QLSTM -> QA3C, USD/TWD)
* Liu et al., *Quantum-Enhanced RL with LSTM Forecasting Signals for Fintech Trading* (A3C vs QA3C, S&P 500 + macro)

to **5 NIFTY 50 stocks + cash**, with Indian macro inputs and a **continuous portfolio-allocation** agent.

## What is new compared with the base papers
| Base papers | This project |
|---|---|
| 1 asset, discrete buy/hold/sell | 5 stocks + cash, continuous long-only weights (softmax), no leverage |
| US yields, US VIX, Fed funds, HY spread | India VIX, G-Sec 2Y/5Y/10Y (+slopes), T-bills, RBI repo, USD/INR, Brent, Nifty stress, optional AAA-5Y credit spread |
| Plain RY angle encoding only | **5 selectable quantum encodings** (`angle_ry`, `dense_angle`, `iqp`, `amplitude`, `reuploading`) used in QLSTM *and* QA3C -> encoding ablation (requested by your guide) |
| No transaction costs (paper 1) | Explicit cost per unit traded (default 0.10 %), turnover reported |
| Accuracy / return only | Sharpe, Sortino, max drawdown, Calmar, turnover, vs equal-weight / buy-and-hold / NIFTY benchmarks |
| QLSTM vs nothing | QLSTM vs classical LSTM vs zero / mean / Ridge / MLP baselines |

## Quick start (Windows / Linux / macOS)
```bash
python -m venv .venv && .venv\Scripts\activate        # source .venv/bin/activate on Linux/Mac
pip install -r requirements.txt
# GPU torch (your GTX 1660 Ti) - install the CUDA build from pytorch.org if pip gave you CPU-only

python -m src.download_data          # stocks + India VIX + USDINR + Brent + US10Y + repo (needs internet)
# --- add Indian yields (see "Data" below), then:
python -m src.build_features         # -> data/processed/features.csv

python -m src.forecast_baselines     # zero / mean / ridge / mlp
python -m src.train_forecast --model lstm
python -m src.train_forecast --model qlstm --encoding angle_ry
python -m src.train_rl --agent a3c  --signals none                                  --tag a3c_noforecast
python -m src.train_rl --agent a3c  --signals outputs/forecast/lstm/signals.csv     --tag a3c_lstm
python -m src.train_rl --agent qa3c --signals outputs/forecast/qlstm_angle_ry/signals.csv --tag qa3c_angle
python -m src.compare                # one results table

python run_all.py --stage all        # everything incl. all 5 encodings (hours)
python run_all.py --stage all --quick --synthetic   # 5-minute code smoke test on FAKE data
```

## Data
Auto-downloaded by `src/download_data.py` (Yahoo Finance): 5 stocks (OHLCV), `^INDIAVIX`, `^NSEI`, `INR=X`, `BZ=F`, `^TNX`.
RBI repo-rate history is in `src/config.py` (**verify against rbi.org.in**).

**Indian G-Sec yields / T-bill / credit spreads are not available from a free stable API.** Get daily series from RBI DBIE, FBIL,
CCIL or an Investing.com export, then import each one:
```bash
python -m src.import_yields --tenor y2  --file India_2Y.csv
python -m src.import_yields --tenor y5  --file India_5Y.csv
python -m src.import_yields --tenor y10 --file India_10Y.csv
python -m src.import_yields --tenor tb91 --file India_91D_TBill.csv
python -m src.import_yields --tenor aaa_5y --file AAA_5Y_corporate.csv   # optional credit proxy -> credit spread = aaa_5y - y5
```
Without these, `build_features` falls back to the monthly FRED/OECD India 10Y series (delayed 45 days) - OK for a first run, weak for the paper.
`data/templates/india_rates_template.csv` shows the layout (**its numbers are placeholders**).

### Look-ahead protection
All macro series are lagged by their publication delay (`MACRO_LAG_DAYS` in `config.py`), scalers are fit on the training
period only, targets (`tgt_*`) are never inputs, and splits are strictly chronological 70/15/15.

## Pipeline
```
features.csv --> LSTM / QLSTM(encoding) --> signals.csv (pred return + P(up) per stock)
                                              |
state = [signals, stock ret5/vol20/RSI, macro, current weights]
                                              v
                      A3C / QA3C(encoding)  --> weights (5 stocks + cash) --> reward = log growth net of cost - drawdown penalty
```
Model selection for the RL agent uses **validation Sharpe**; the test period is touched once at the end.

## Honest caveats (put these in the paper)
1. Quantum circuits run on a **classical simulator**; any gain is a statement about the model class, not quantum advantage.
2. QLSTM signals on the training rows are **in-sample**; RL is trained on them (as in the base papers). Report test-period results only.
3. **Survivorship bias:** today's top-5 NIFTY names were not necessarily top-5 in 2018. Treat results as "large, liquid, still-listed stocks".
4. RL results are high-variance: run >= 5 seeds (`--seed`) and report mean +/- std before claiming that QA3C or an encoding beats A3C.
5. One test window (~1.5 years) is a single market regime. Consider walk-forward windows or a second period (e.g. 2020 crash).
6. Daily directional accuracy near 50 % is normal; the LSTM v1/v2 results you already had are consistent with that. Judge forecasts by IC and by portfolio impact.
7. A3C workers are threads (Windows-safe). PennyLane is not thread-safe, so circuit calls are serialised with a lock: extra workers give little speed-up for QA3C. Use `--workers 2-4`.

## Speed knobs (QLSTM / QA3C are slow on a simulator)
`--qubits 4` (QLSTM default) / `--qubits 6` (RL default), `--depth`, `--lookback`, `--hidden`, `--episodes`, `--ep-len`, `--workers`.
Quantum simulation runs on CPU; classical LSTM/A3C can use the GPU only for the LSTM (`--device cuda`).
