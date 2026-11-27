# Configure these three environment variables before Task Scheduler execution.
$ErrorActionPreference = 'Stop'
if (-not $env:R5_MULTI_SEED_ROOT) { throw 'Set R5_MULTI_SEED_ROOT' }
if (-not $env:R5_PRIMARY_EPISODES) { throw 'Set R5_PRIMARY_EPISODES' }
if (-not $env:R5_OUT_ROOT) { throw 'Set R5_OUT_ROOT' }
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
python -u scripts/r5_vehicle_aware_benchmark.py `
  --config configs/paper.yaml `
  --r5-settings configs/r5_vehicle.json `
  --multi-seed-root $env:R5_MULTI_SEED_ROOT `
  --primary-episodes $env:R5_PRIMARY_EPISODES `
  --out-root $env:R5_OUT_ROOT `
  --phase all
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
