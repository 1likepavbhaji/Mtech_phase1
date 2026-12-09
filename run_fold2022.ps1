# Walk-forward fold 2: train 2012-2021, test Jan 2022 - Dec 2023 (2022 bear market, then recovery).
# Buy & hold on the test period: +0.4%, worst drop -23.2%  ->  an agent that only stays long cannot look good here.
# Forecast: LSTM trained to 2020 (val 2021), outputs/forecast/liu/lstm_to2021, so it never sees the test years.
# Usage, one per PowerShell window:
#   cd D:\quant\code\india_qlstm_qa3c; .\run_fold2022.ps1 1      (then 2, 3, 4)
param([Parameter(Mandatory = $true)][ValidateSet(1, 2, 3, 4)][int]$Window)
Set-Location $PSScriptRoot

$F      = "--features data/processed/liu_sp500_weekly_ext.csv --reward pct --episodes 1000"
$FOLD   = "--signals outputs/forecast/liu/lstm_to2021/signals.csv --protocol custom --train 2012-01-01:2021-12-31 --test 2022-01-01:2023-12-31"
$DENSE  = "--agent qa3c --encoding dense_angle --qubits 8 --backend torch"
$ANGLE  = "--agent qa3c --encoding angle_ry --qubits 8 --backend torch"
$AMP3   = "--agent qa3c --encoding amplitude --qubits 3 --backend torch"
$A3C    = "--agent a3c"
$SHARED = "--arch liu_shared"

$runs = @{
  1 = @("$DENSE $SHARED $FOLD --seed 42 --tag fold2022_shared_dense_s42",
        "$DENSE $SHARED $FOLD --seed 1 --tag fold2022_shared_dense_s1")
  2 = @("$DENSE $FOLD --seed 42 --tag fold2022_qa3c_dense_s42",
        "$DENSE $FOLD --seed 1 --tag fold2022_qa3c_dense_s1")
  3 = @("$ANGLE $FOLD --seed 42 --tag fold2022_qa3c_angle_s42",
        "$ANGLE $FOLD --seed 1 --tag fold2022_qa3c_angle_s1")
  4 = @("$AMP3 $SHARED $FOLD --seed 42 --tag fold2022_shared_amp3_s42",
        "$AMP3 $SHARED $FOLD --seed 1 --tag fold2022_shared_amp3_s1",
        "$A3C $FOLD --seed 42 --tag fold2022_a3c_s42",
        "$A3C $FOLD --seed 1 --tag fold2022_a3c_s1",
        "$A3C $SHARED $FOLD --seed 42 --tag fold2022_shared_a3c_s42",
        "$A3C $SHARED $FOLD --seed 1 --tag fold2022_shared_a3c_s1")
}

foreach ($r in $runs[$Window]) {
  $cmd = "python -m src.train_liu $F $r"
  Write-Host "`n>>> $cmd" -ForegroundColor Cyan
  Invoke-Expression $cmd
}
