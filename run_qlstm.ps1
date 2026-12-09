# QLSTM + QA3C: the final setup (stationary state + mtm reward, 1000 episodes) with ONE change:
# the forecast signal comes from a QLSTM instead of the LSTM. Same folds, same seeds, same agent settings,
# so each run pairs with an existing mtm* LSTM run.
#   forecasters (new, same settings as lstm_to*, only --model qlstm): outputs/forecast/liu/qlstm_to2019 / _to2021 / _to2022
#   qmtm2023_qlstm_amp3_*         train 2012-2022, test 2023-2025   (pairs with mtm2023_qa3c_amp3_*)
#   qmtm2022_qlstm_shared_amp3_*  train 2012-2021, test 2022-2023   (pairs with mtm2022_shared_amp3_*)
#   qmtm2020_qlstm_shared_amp3_*  train 2012-2019, test 2020-2021   (pairs with mtm2020_shared_amp3_*)
# New tags only (prefix qmtm); no existing run, forecaster or code is changed.
# Usage, one per PowerShell window (13 runs, about 2.5 to 3 hours with all 4 windows at once):
#   cd D:\quant\code\india_qlstm_qa3c; .\run_qlstm.ps1 1      (then 2, 3, 4)
param([Parameter(Mandatory = $true)][ValidateSet(1, 2, 3, 4)][int]$Window)
Set-Location $PSScriptRoot

$F      = "--features data/processed/liu_sp500_weekly_ext.csv --reward mtm --episodes 1000 --state stationary"
$Q20    = "--signals outputs/forecast/liu/qlstm_to2019/signals.csv --protocol custom --train 2012-01-01:2019-12-31 --test 2020-01-01:2021-12-31"
$Q22    = "--signals outputs/forecast/liu/qlstm_to2021/signals.csv --protocol custom --train 2012-01-01:2021-12-31 --test 2022-01-01:2023-12-31"
$Q23    = "--signals outputs/forecast/liu/qlstm_to2022/signals.csv --protocol custom --train 2012-01-01:2022-12-31 --test 2023-01-01:2025-11-30"
$AMP3   = "--agent qa3c --encoding amplitude --qubits 3 --backend torch"
$SHARED = "--arch liu_shared"

$runs = @{
  1 = @("$AMP3 $Q23 --seed 42 --tag qmtm2023_qlstm_amp3_s42",
        "$AMP3 $Q23 --seed 1 --tag qmtm2023_qlstm_amp3_s1",
        "$AMP3 $Q23 --seed 2 --tag qmtm2023_qlstm_amp3_s2")
  2 = @("$AMP3 $Q23 --seed 3 --tag qmtm2023_qlstm_amp3_s3",
        "$AMP3 $Q23 --seed 4 --tag qmtm2023_qlstm_amp3_s4",
        "$AMP3 $SHARED $Q20 --seed 42 --tag qmtm2020_qlstm_shared_amp3_s42")
  3 = @("$AMP3 $SHARED $Q22 --seed 42 --tag qmtm2022_qlstm_shared_amp3_s42",
        "$AMP3 $SHARED $Q22 --seed 1 --tag qmtm2022_qlstm_shared_amp3_s1",
        "$AMP3 $SHARED $Q22 --seed 2 --tag qmtm2022_qlstm_shared_amp3_s2",
        "$AMP3 $SHARED $Q20 --seed 1 --tag qmtm2020_qlstm_shared_amp3_s1")
  4 = @("$AMP3 $SHARED $Q22 --seed 3 --tag qmtm2022_qlstm_shared_amp3_s3",
        "$AMP3 $SHARED $Q22 --seed 4 --tag qmtm2022_qlstm_shared_amp3_s4",
        "$AMP3 $SHARED $Q20 --seed 2 --tag qmtm2020_qlstm_shared_amp3_s2")
}

foreach ($r in $runs[$Window]) {
  $cmd = "python -m src.train_liu $F $r"
  Write-Host "`n>>> $cmd" -ForegroundColor Cyan
  Invoke-Expression $cmd
}
