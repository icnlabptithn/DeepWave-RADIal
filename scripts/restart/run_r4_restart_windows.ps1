# Edit these two paths; arrange Task Scheduler action to run powershell.exe -File thisscript.ps1
$project = 'D:\PATH\TO\DeepWave-RADIal'
Set-Location $project
python -u scripts/r4_vehicle_hard_benchmark.py `
 --config configs/paper.yaml `
 --multi-seed-root 'D:\REPLACE\results\multiseed' `
 --primary-episodes 'D:\REPLACE\results\R3_fixed_300_fix1\episodes.csv' `
 --hard-settings configs/r4_hard.json `
 --out-root 'D:\REPLACE\results\R4_exact_hard_v1' `
 --assumed-speed 10 --tracking-speed 3 --trace-first 2 --phase all
exit $LASTEXITCODE
