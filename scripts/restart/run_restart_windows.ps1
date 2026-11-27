# Edit the 3 absolute paths. Task Scheduler trigger: At startup;
# action powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\PATH\TO\DeepWave-RADIal\scripts\restart\run_restart_windows.ps1
$ProjectDir = 'C:\PATH\TO\DeepWave-RADIal'
$DataRoot = 'D:\RADIal\RADIal'
$RunRoot = 'D:\RADIal\runs\paper01'
$Python = 'python'
Set-Location $ProjectDir
New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null
while ($true) {
    & $Python -u deepwave_revision.py --config configs/paper.yaml `
      --data-root $DataRoot --run-root $RunRoot --device cuda `
      all --n 300 --assumed-speed 10 2>&1 | Tee-Object -FilePath "$RunRoot\pipeline.log" -Append
    if ($LASTEXITCODE -eq 0) { Write-Host 'PIPELINE COMPLETE'; break }
    Write-Warning "Failure (exit $LASTEXITCODE), inspect pipeline.log. Retry after 60s."
    Start-Sleep -Seconds 60
}
