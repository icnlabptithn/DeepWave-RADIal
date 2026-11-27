# Edit paths before registering this script in Windows Task Scheduler (At startup).
$ErrorActionPreference='Stop'
$project = 'D:\PATH\TO\DeepWave-RADIal'
$python = 'D:\venv\Scripts\python.exe'
$seeds = 'D:\results\multiseed'
$episodes = 'D:\results\R3_fixed_300_fix1\episodes.csv'
$r5 = 'D:\results\R5_vehicle_boundary_v1'
$out = 'D:\results\R6_GT_lattice_v1'
Set-Location $project
& $python -u scripts/r6_gt_vehicle_reference.py --config configs/paper.yaml --r5-settings configs/r5_vehicle.json --multi-seed-root $seeds --primary-episodes $episodes --r5-results $r5 --out-root $out --phase all
if ($LASTEXITCODE -ne 0) { throw "R6 exited with status $LASTEXITCODE" }
