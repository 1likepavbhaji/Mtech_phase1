# Reward fix: the same runs as stat2022_* / stat2023_* (stationary state, same seeds, forecasters, 1000 episodes),
# with ONE change: --reward mtm (percent change of the account every week).
# Liu's reward pays only on a sell, so holding a rising position and sitting in cash both earn 0 reward;
# mtm rewards holding a rising position (buy & hold 2023-25: reward 55 instead of 0).
#   mtm2022_*  train 2012-2021, test 2022-2023   (compare with stat2022_*; buy & hold +0.4 %, worst drop -23 %)
#   mtm2023_*  train 2012-2022, test 2023-2025   (compare with stat2023_*; buy & hold +67.9 %)
# Usage, one per PowerShell window (16 runs, about 5 to 6 hours with all 4 windows at once):
#   cd D:\quant\code\india_qlstm_qa3c; .\run_mtm.ps1 1      (then 2, 3, 4)
param([Parameter(Mandatory = $true)][ValidateSet(1, 2, 3, 4)][int]$Window)
Set-Location $PSScriptRoot

$F      = "--features data/processed/liu_sp500_weekly_ext.csv --reward mtm --episodes 1000 --state stationary"
$F22    = "--signals outputs/forecast/liu/lstm_to2021/signals.csv --protocol custom --train 2012-01-01:2021-12-31 --test 2022-01-01:2023-12-31"
$F23    = "--signals outputs/forecast/liu/lstm_to2022/signals.csv --protocol custom --train 2012-01-01:2022-12-31 --test 2023-01-01:2025-11-30"
$DENSE  = "--agent qa3c --encoding dense_angle --qubits 8 --backend torch"
$ANGLE  = "--agent qa3c --encoding angle_ry --qubits 8 --backend torch"
$AMP3   = "--agent qa3c --encoding amplitude --qubits 3 --backend torch"
$A3C    = "--agent a3c"
$SHARED = "--arch liu_shared"

$runs = @{
  1 = @("$DENSE $F22 --seed 42 --tag mtm2022_qa3c_dense_s42",
        "$DENSE $F22 --seed 1 --tag mtm2022_qa3c_dense_s1",
        "$A3C $F22 --seed 42 --tag mtm2022_a3c_s42",
        "$A3C $F22 --seed 1 --tag mtm2022_a3c_s1")
  2 = @("$DENSE $F23 --seed 42 --tag mtm2023_qa3c_dense_s42",
        "$DENSE $F23 --seed 1 --tag mtm2023_qa3c_dense_s1",
        "$A3C $F23 --seed 42 --tag mtm2023_a3c_s42",
        "$A3C $F23 --seed 1 --tag mtm2023_a3c_s1")
  3 = @("$ANGLE $F22 --seed 42 --tag mtm2022_qa3c_angle_s42",
        "$ANGLE $F22 --seed 1 --tag mtm2022_qa3c_angle_s1",
        "$AMP3 $SHARED $F22 --seed 42 --tag mtm2022_shared_amp3_s42",
        "$AMP3 $SHARED $F22 --seed 1 --tag mtm2022_shared_amp3_s1")
  4 = @("$ANGLE $F23 --seed 42 --tag mtm2023_qa3c_angle_s42",
        "$ANGLE $F23 --seed 1 --tag mtm2023_qa3c_angle_s1",
        "$AMP3 $F23 --seed 42 --tag mtm2023_qa3c_amp3_s42",
        "$AMP3 $F23 --seed 1 --tag mtm2023_qa3c_amp3_s1")
}

foreach ($r in $runs[$Window]) {
  $cmd = "python -m src.train_liu $F $r"
  Write-Host "`n>>> $cmd" -ForegroundColor Cyan
  Invoke-Expression $cmd
}
