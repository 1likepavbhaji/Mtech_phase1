# Fix test: the same runs as fold2022_* and split2023_*, with ONE change: --state stationary (changes / distance
# from trend instead of raw macro levels).  Same seeds (42, 1), same forecasters, same 1000 episodes, same sizes,
# so any difference comes from the state alone.
#   stat2022_*  train 2012-2021, test 2022-2023   (compare with fold2022_*;  buy & hold +0.4 %, worst drop -23 %)
#   stat2023_*  train 2012-2022, test 2023-2025   (compare with split2023_*; buy & hold +67.9 %)
# Usage, one per PowerShell window (20 runs, about 4 to 5 hours with all 4 windows at once):
#   cd D:\quant\code\india_qlstm_qa3c; .\run_stationary.ps1 1      (then 2, 3, 4)
param([Parameter(Mandatory = $true)][ValidateSet(1, 2, 3, 4)][int]$Window)
Set-Location $PSScriptRoot

$F      = "--features data/processed/liu_sp500_weekly_ext.csv --reward pct --episodes 1000 --state stationary"
$F22    = "--signals outputs/forecast/liu/lstm_to2021/signals.csv --protocol custom --train 2012-01-01:2021-12-31 --test 2022-01-01:2023-12-31"
$F23    = "--signals outputs/forecast/liu/lstm_to2022/signals.csv --protocol custom --train 2012-01-01:2022-12-31 --test 2023-01-01:2025-11-30"
$DENSE  = "--agent qa3c --encoding dense_angle --qubits 8 --backend torch"
$ANGLE  = "--agent qa3c --encoding angle_ry --qubits 8 --backend torch"
$AMP3   = "--agent qa3c --encoding amplitude --qubits 3 --backend torch"
$A3C    = "--agent a3c"
$SHARED = "--arch liu_shared"

$runs = @{
  1 = @("$DENSE $F22 --seed 42 --tag stat2022_qa3c_dense_s42",
        "$DENSE $F22 --seed 1 --tag stat2022_qa3c_dense_s1",
        "$A3C $F22 --seed 42 --tag stat2022_a3c_s42",
        "$A3C $F22 --seed 1 --tag stat2022_a3c_s1",
        "$AMP3 $SHARED $F22 --seed 42 --tag stat2022_shared_amp3_s42")
  2 = @("$DENSE $F23 --seed 42 --tag stat2023_qa3c_dense_s42",
        "$DENSE $F23 --seed 1 --tag stat2023_qa3c_dense_s1",
        "$A3C $F23 --seed 42 --tag stat2023_a3c_s42",
        "$A3C $F23 --seed 1 --tag stat2023_a3c_s1",
        "$AMP3 $F23 --seed 42 --tag stat2023_qa3c_amp3_s42")
  3 = @("$ANGLE $F22 --seed 42 --tag stat2022_qa3c_angle_s42",
        "$ANGLE $F22 --seed 1 --tag stat2022_qa3c_angle_s1",
        "$DENSE $SHARED $F22 --seed 42 --tag stat2022_shared_dense_s42",
        "$DENSE $SHARED $F22 --seed 1 --tag stat2022_shared_dense_s1",
        "$AMP3 $SHARED $F22 --seed 1 --tag stat2022_shared_amp3_s1")
  4 = @("$ANGLE $F23 --seed 42 --tag stat2023_qa3c_angle_s42",
        "$ANGLE $F23 --seed 1 --tag stat2023_qa3c_angle_s1",
        "$DENSE $SHARED $F23 --seed 42 --tag stat2023_shared_dense_s42",
        "$DENSE $SHARED $F23 --seed 1 --tag stat2023_shared_dense_s1",
        "$AMP3 $F23 --seed 1 --tag stat2023_qa3c_amp3_s1")
}

foreach ($r in $runs[$Window]) {
  $cmd = "python -m src.train_liu $F $r"
  Write-Host "`n>>> $cmd" -ForegroundColor Cyan
  Invoke-Expression $cmd
}
