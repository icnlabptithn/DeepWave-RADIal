# Register as a Windows Task Scheduler task at logon/startup if automatic recovery is wanted.
$ErrorActionPreference = 'Stop'
$ProjectDir = 'C:\RADIal_TIV_R3'
$MultiSeedRoot = 'D:\RADIal_results\multiseed'
$ResultRoot = 'D:\RADIal_results\R3_fixed_300'
Set-Location $ProjectDir
$arguments = @('-u','scripts/r3_rebenchmark.py','--config','configs/paper.yaml',
  '--multi-seed-root',$MultiSeedRoot,'--out-root',$ResultRoot,'--n','300',
  '--selection-seed','2026','--assumed-speed','10')
while ($true) {
    & python @arguments
    if ($LASTEXITCODE -eq 0) { break }
    Write-Host "R3 interrupted/error ($LASTEXITCODE): retry in 20s; protocols prevent unsafe mixing."
    Start-Sleep -Seconds 20
}
