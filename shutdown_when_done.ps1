# Shuts the PC down once a set of runs is over.  Checks every minute.
# "Over" = all expected runs (folders outputs\rl\liu\<Prefix>*) have metrics.json, OR no train_liu process has been
# running for 2 checks in a row (so a crashed run does not keep the PC on; 2 checks so the gap between two runs is
# not mistaken for the end).  Shutdown waits 2 minutes; cancel it with:  shutdown /a
#   cd D:\quant\code\india_qlstm_qa3c; .\shutdown_when_done.ps1 -Prefix stat -Expected 16
param([string]$Prefix = "stat", [int]$Expected = 16)
Set-Location $PSScriptRoot
$idle = 0
while ($true) {
  $done = @(Get-ChildItem outputs\rl\liu -Directory -Filter "$Prefix*" |
            Where-Object { Test-Path (Join-Path $_.FullName 'metrics.json') }).Count
  $running = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
               Where-Object { $_.CommandLine -like '*src.train_liu*' }).Count
  Write-Host ("{0}  finished {1}/{2}, training processes running: {3}" -f (Get-Date -Format 'HH:mm'), $done, $Expected, $running)
  if ($running -eq 0) { $idle++ } else { $idle = 0 }
  if ($done -ge $Expected -or $idle -ge 2) { break }
  Start-Sleep -Seconds 60
}
Write-Host "Runs are over. Shutting down in 2 minutes (type  shutdown /a  in any window to cancel)." -ForegroundColor Yellow
shutdown /s /t 120 /c "$Prefix runs finished"
