# Parameter-Shared Quantum Temporal Learning for Financial Trading Decision Support

A hybrid quantum–classical trading system. A recurrent forecaster (classical LSTM or quantum LSTM) predicts next week's
market move, and a reinforcement-learning agent (classical A3C or quantum A3C) uses that forecast together with market
and macroeconomic indicators to decide whether to buy, hold or sell.

The study builds on Liu et al. (2025), *Quantum-Enhanced Reinforcement Learning with LSTM Forecasting Signals for
Optimizing Fintech Trading Decisions*, and asks whether a small, parameter-efficient quantum agent can match a classical
agent on market data it has never seen.

## Pipeline
```
weekly market + macro data (S&P 500, VIX, interest rates, bond yields, credit spread)
        |
        v
  LSTM / QLSTM forecaster  -->  next-week return forecast
        |
        v
state = market indicators + forecast + current position
        |
        v
  A3C / QA3C agent  -->  buy / hold / sell
```

## Models
**Forecasters**
- LSTM: classical recurrent network
- QLSTM: LSTM whose gates are variational quantum circuits

**Trading agents (actor–critic)**
- A3C: classical actor and critic networks
- QA3C: actor and critic built on variational quantum circuits (RY/RZ rotations, CNOT ring entanglement)
- Parameter-shared QA3C: one quantum circuit shared by the actor and the critic, roughly halving the parameter count

**Quantum data encodings compared**
- angle encoding
- dense angle encoding
- amplitude encoding (8 inputs on 3 qubits)
- IQP encoding
- data re-uploading

## What the study covers
1. **Replication** of the reference study's classical and quantum A3C agents on weekly S&P 500 data.
2. **Encoding study**: how the choice of quantum encoding affects returns and parameter count.
3. **Out-of-sample evaluation**: data extended to 2012–2025, with walk-forward testing on three separate market
   periods (2020–21, 2022–23, 2023–25), always training on earlier years only.
4. **Environment improvements**: stationary inputs (recent changes instead of raw levels) and a mark-to-market reward
   paid every week.
5. **Quantum vs classical comparison**: return, Sharpe ratio, drawdown and parameter count across multiple seeds.
6. **Forecaster analysis**: whether LSTM and QLSTM forecasts capture large market moves.

## Repository layout
```
src/
  liu_data.py         weekly S&P 500 + macro dataset
  liu_env.py          trading environment (buy / hold / sell, transaction cost, reward options)
  train_liu.py        train and evaluate A3C / QA3C agents
  train_forecast.py   train LSTM / QLSTM forecasters and export signals
  agents.py           classical and quantum actor-critic networks
  quantum_layers.py   variational quantum circuit with selectable encodings
  qlstm.py            QLSTM and classical LSTM
  a3c.py              asynchronous advantage actor-critic training loop
  metrics.py          return, Sharpe, drawdown and other performance metrics
  eval_liu_saved.py   evaluate saved agents on any date range
  spike_analysis.py   forecaster analysis on large market moves
data/                 raw and processed datasets
outputs/              trained forecasters, agents and evaluation results
run_*.ps1             experiment run scripts (one PowerShell window each)
```

The repository also contains groundwork for the next phase: a multi-asset NIFTY 50 portfolio agent with Indian macro
inputs (`build_features.py`, `portfolio_env.py`, `train_rl.py`) and a USD/INR currency-trading experiment
(`fx_features.py`, `fx_env.py`, `train_fx.py`).

## Usage
```bash
pip install -r requirements.txt

# forecaster (trained on 2012-2021, validated on 2022, tested from 2023)
python -m src.train_forecast --features data/processed/liu_sp500_weekly_ext.csv --model lstm --target next \
    --input-prefix x_ --select last --val-start 2022-01-01 --test-start 2023-01-01 --tag liu/lstm_to2022

# quantum agent: amplitude encoding on 3 qubits, train 2012-2022, test 2023-2025
python -m src.train_liu --features data/processed/liu_sp500_weekly_ext.csv --state stationary --reward mtm \
    --episodes 1000 --agent qa3c --encoding amplitude --qubits 3 --backend torch \
    --signals outputs/forecast/liu/lstm_to2022/signals.csv --protocol custom \
    --train 2012-01-01:2022-12-31 --test 2023-01-01:2025-11-30 --seed 42 --tag my_run

# classical agent: replace the agent flags with
#   --agent a3c
```
Results are written to `outputs/rl/liu/<tag>/`.
