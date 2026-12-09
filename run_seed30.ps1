# Supervisor's point 1: the seeds that reached 30 %+ in the Liu-style (in-sample) runs, retrained OUT of sample.
# Everything is identical to the in-sample run of the same seed (encoding, qubits, seed, LSTM signal, points reward,
# raw-level state), except the training data:
#   in-sample (existing)  : trained and tested on Jan 2022 - Apr 2024
#   out-of-sample (these) : trained on 2012-2021, tested on the SAME weeks Jan 2022 - Apr 2024
# Forecast: LSTM trained to 2020 (val 2021), so it never sees the test weeks either.
# 1000 episodes x 522 training weeks = more training steps than the in-sample 3000 x 121.
#   dense angle 8q : seed 3 (47.5 % in-sample), seed 42, seed 4
#   amplitude 3q   : seed 3 (33.8 %), seed 4 (29.0 %), seed 42
# Usage, one per PowerShell window (about 2.5 hours):
#   cd D:\quant\code\india_qlstm_qa3c; .\run_seed30.ps1 1      (then 2, 3, 4)
param([Parameter(Mandatory = $true)][ValidateSet(1, 2, 3, 4)][int]$Window)
Set-Location $PSScriptRoot

$F     = "--features data/processed/liu_sp500_weekly_ext.csv --reward points --episodes 1000"
$OOS   = "--signals outputs/forecast/liu/lstm_to2021/signals.csv --protocol custom --train 2012-01-01:2021-12-31 --test 2022-01-01:2024-04-30"
$DENSE = "--agent qa3c --encoding dense_angle --qubits 8 --backend torch"
$AMP3  = "--agent qa3c --encoding amplitude --qubits 3 --backend torch"

$runs = @{
  1 = @("$DENSE $OOS --seed 3 --tag oos_dense_s3")
  2 = @("$DENSE $OOS --seed 42 --tag oos_dense_s42")
  3 = @("$DENSE $OOS --seed 4 --tag oos_dense_s4")
  4 = @("$AMP3 $OOS --seed 3 --tag oos_amp3_s3",
        "$AMP3 $OOS --seed 4 --tag oos_amp3_s4",
        "$AMP3 $OOS --seed 42 --tag oos_amp3_s42")
}

foreach ($r in $runs[$Window]) {
  $cmd = "python -m src.train_liu $F $r"
  Write-Host "`n>>> $cmd" -ForegroundColor Cyan
  Invoke-Expression $cmd
}
