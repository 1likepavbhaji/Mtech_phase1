# Second set of post-viva runs (same as RUNS_next.txt).  Usage, one per PowerShell window:
#   cd D:\quant\code\india_qlstm_qa3c; .\run_next.ps1 1      (then 2, 3, 4 in the other windows)
param([Parameter(Mandatory = $true)][ValidateSet(1, 2, 3, 4)][int]$Window)
Set-Location $PSScriptRoot

$F      = "--features data/processed/liu_sp500_weekly_ext.csv --reward pct --episodes 1000"
$SPLIT  = "--signals outputs/forecast/liu/lstm_to2022/signals.csv --protocol custom --train 2012-01-01:2022-12-31 --test 2023-01-01:2025-11-30"
$MONTHS = "--protocol months"
$DENSE  = "--agent qa3c --encoding dense_angle --qubits 8 --backend torch"
$ANGLE  = "--agent qa3c --encoding angle_ry --qubits 8 --backend torch"
$AMP3   = "--agent qa3c --encoding amplitude --qubits 3 --backend torch"
$A3C    = "--agent a3c"
$SHARED = "--arch liu_shared"

$runs = @{
  1 = @("$DENSE $MONTHS --seed 42 --tag months_qa3c_dense_s42",
        "$DENSE $MONTHS --seed 1 --tag months_qa3c_dense_s1",
        "$A3C $SPLIT --seed 42 --tag split2023_a3c_points_s42 --reward points",
        "$A3C $SPLIT --seed 1 --tag split2023_a3c_points_s1 --reward points")
  2 = @("$ANGLE $MONTHS --seed 42 --tag months_qa3c_angle_s42",
        "$ANGLE $MONTHS --seed 1 --tag months_qa3c_angle_s1",
        "$A3C $MONTHS --seed 42 --tag months_a3c_s42",
        "$A3C $MONTHS --seed 1 --tag months_a3c_s1")
  3 = @("$DENSE $SHARED $SPLIT --seed 42 --tag shared2023_qa3c_dense_s42",
        "$DENSE $SHARED $SPLIT --seed 1 --tag shared2023_qa3c_dense_s1")
  4 = @("$AMP3 $MONTHS --seed 42 --tag months_qa3c_amp3_s42",
        "$AMP3 $MONTHS --seed 1 --tag months_qa3c_amp3_s1",
        "$AMP3 $SHARED $SPLIT --seed 42 --tag shared2023_qa3c_amp3_s42",
        "$AMP3 $SHARED $SPLIT --seed 1 --tag shared2023_qa3c_amp3_s1",
        "$A3C $SHARED $SPLIT --seed 42 --tag shared2023_a3c_s42",
        "$A3C $SHARED $SPLIT --seed 1 --tag shared2023_a3c_s1")
}

foreach ($r in $runs[$Window]) {
  $cmd = "python -m src.train_liu $F $r"     # a later --reward points overrides the pct default above
  Write-Host "`n>>> $cmd" -ForegroundColor Cyan
  Invoke-Expression $cmd
}
