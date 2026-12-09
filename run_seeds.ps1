# More seeds for the final setup (stationary state + mtm reward), so each main result rests on 5 seeds
# (2022-23 and 2023-25) or 3 seeds (2020-21). Seeds fixed in advance; every seed is reported, none dropped.
#   2023-25 : amplitude 3q, classical A3C, dense angle   + seeds 3, 4
#   2022-23 : shared amplitude 3q, classical A3C, dense  + seeds 3, 4
#   2020-21 : amplitude 3q, shared amplitude, A3C, dense + seed 2
# Usage, one per PowerShell window (16 runs, about 5 to 6 hours with all 4 windows at once):
#   cd D:\quant\code\india_qlstm_qa3c; .\run_seeds.ps1 1      (then 2, 3, 4)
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
  1 = @("$DENSE $F23 --seed 3 --tag mtm2023_qa3c_dense_s3",
        "$DENSE $F23 --seed 4 --tag mtm2023_qa3c_dense_s4",
        "$A3C $F20 --seed 2 --tag mtm2020_a3c_s2")
  2 = @("$DENSE $F22 --seed 3 --tag mtm2022_qa3c_dense_s3",
        "$DENSE $F22 --seed 4 --tag mtm2022_qa3c_dense_s4")
  3 = @("$AMP3 $F23 --seed 3 --tag mtm2023_qa3c_amp3_s3",
        "$AMP3 $F23 --seed 4 --tag mtm2023_qa3c_amp3_s4",
        "$AMP3 $SHARED $F22 --seed 3 --tag mtm2022_shared_amp3_s3",
        "$AMP3 $SHARED $F22 --seed 4 --tag mtm2022_shared_amp3_s4",
        "$DENSE $F20 --seed 2 --tag mtm2020_qa3c_dense_s2")
  4 = @("$A3C $F23 --seed 3 --tag mtm2023_a3c_s3",
        "$A3C $F23 --seed 4 --tag mtm2023_a3c_s4",
        "$A3C $F22 --seed 3 --tag mtm2022_a3c_s3",
        "$A3C $F22 --seed 4 --tag mtm2022_a3c_s4",
        "$AMP3 $F20 --seed 2 --tag mtm2020_qa3c_amp3_s2",
        "$AMP3 $SHARED $F20 --seed 2 --tag mtm2020_shared_amp3_s2")
}

foreach ($r in $runs[$Window]) {
  $cmd = "python -m src.train_liu $F $r"
  Write-Host "`n>>> $cmd" -ForegroundColor Cyan
  Invoke-Expression $cmd
}
