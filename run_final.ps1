# Locked setup (stationary state + mtm reward), two additions:
#   1. a THIRD walk-forward fold: train 2012-2019, test 2020-2021 (COVID crash -32 % then rally; buy & hold +44.6 %)
#      forecaster: outputs/forecast/liu/lstm_to2019 (val 2019, never sees 2020-21)
#   2. a third seed (s2) for the 2022-23 and 2023-25 folds, so every main result has 3 seeds
# Same settings as run_mtm.ps1 otherwise (1000 episodes, same encodings and sizes).
# Usage, one per PowerShell window (14 runs, about 4 to 5 hours with all 4 windows at once):
#   cd D:\quant\code\india_qlstm_qa3c; .\run_final.ps1 1      (then 2, 3, 4)
param([Parameter(Mandatory = $true)][ValidateSet(1, 2, 3, 4)][int]$Window)
Set-Location $PSScriptRoot

$F      = "--features data/processed/liu_sp500_weekly_ext.csv --reward mtm --episodes 1000 --state stationary"
$F20    = "--signals outputs/forecast/liu/lstm_to2019/signals.csv --protocol custom --train 2012-01-01:2019-12-31 --test 2020-01-01:2021-12-31"
$F22    = "--signals outputs/forecast/liu/lstm_to2021/signals.csv --protocol custom --train 2012-01-01:2021-12-31 --test 2022-01-01:2023-12-31"
$F23    = "--signals outputs/forecast/liu/lstm_to2022/signals.csv --protocol custom --train 2012-01-01:2022-12-31 --test 2023-01-01:2025-11-30"
$DENSE  = "--agent qa3c --encoding dense_angle --qubits 8 --backend torch"
$AMP3   = "--agent qa3c --encoding amplitude --qubits 3 --backend torch"
$A3C    = "--agent a3c"
$SHARED = "--arch liu_shared"

$runs = @{
  1 = @("$DENSE $F20 --seed 42 --tag mtm2020_qa3c_dense_s42",
        "$DENSE $F20 --seed 1 --tag mtm2020_qa3c_dense_s1",
        "$A3C $F20 --seed 42 --tag mtm2020_a3c_s42")
  2 = @("$DENSE $F22 --seed 2 --tag mtm2022_qa3c_dense_s2",
        "$DENSE $F23 --seed 2 --tag mtm2023_qa3c_dense_s2",
        "$A3C $F20 --seed 1 --tag mtm2020_a3c_s1")
  3 = @("$AMP3 $F20 --seed 42 --tag mtm2020_qa3c_amp3_s42",
        "$AMP3 $F20 --seed 1 --tag mtm2020_qa3c_amp3_s1",
        "$AMP3 $SHARED $F20 --seed 42 --tag mtm2020_shared_amp3_s42",
        "$AMP3 $SHARED $F20 --seed 1 --tag mtm2020_shared_amp3_s1")
  4 = @("$AMP3 $F23 --seed 2 --tag mtm2023_qa3c_amp3_s2",
        "$AMP3 $SHARED $F22 --seed 2 --tag mtm2022_shared_amp3_s2",
        "$A3C $F22 --seed 2 --tag mtm2022_a3c_s2",
        "$A3C $F23 --seed 2 --tag mtm2023_a3c_s2")
}

foreach ($r in $runs[$Window]) {
  $cmd = "python -m src.train_liu $F $r"
  Write-Host "`n>>> $cmd" -ForegroundColor Cyan
  Invoke-Expression $cmd
}
