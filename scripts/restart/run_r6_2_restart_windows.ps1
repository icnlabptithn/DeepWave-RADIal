# Run with Task Scheduler at login/startup after setting R62_DATA_ROOT environment variable.
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$base = $env:R62_DATA_ROOT
if (-not $base) { throw 'Set R62_DATA_ROOT environment variable' }
$out = $env:R62_OUTPUT_ROOT
if (-not $out) { $out = Join-Path $base 'R6_2_full_300_v1' }
Set-Location $project
& python -u scripts/r6_2_full_factorial.py `
  --config configs/paper.yaml `
  --r5-settings configs/r5_vehicle.json `
  --primary-episodes (Join-Path $base 'R3_fixed_300_fix1/episodes.csv') `
  --multi-seed-root (Join-Path $base 'multiseed') `
  --r5-results (Join-Path $base 'R5_vehicle_boundary_v1') `
  --r6-results (Join-Path $base 'R6_GT_lattice_v1') `
  --out-root $out --phase all
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& python -u scripts/r6_2_validate_outputs.py --out-root $out --require-replay
exit $LASTEXITCODE
