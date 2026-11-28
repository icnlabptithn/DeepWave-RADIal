# Changelog

Revision stages of the DeepWave–RADIal code. Each stage is additive: earlier scripts and output formats are kept so that earlier runs
remain reproducible.

## R2 — paper-aligned rerun of the DeepWave source
- `deepwave_revision.py` with resumable training (model, optimiser, RNG and batch cursor), per-frame prediction cache, fixed episode
  manifest, point-agent benchmark, map metrics (macro and micro), calibration, plots and audit.
- Projection ablations (nearest, bilinear, conservative, max-overlap), inflation/clearance baselines, threshold and λ sweeps,
  speed-cost sweep, paired statistics, vehicle footprint and bicycle tracking audit, temporal replay on registered map pairs,
  multi-seed driver and model profile (parameters, approximate MACs).
- See `SOURCE_REPAIRS.md` for changes relative to the original DeepWave scripts.

## R3 — fixed 300-episode benchmark
- Ground-truth-valid, vehicle-footprint-valid, 4-connected start/goal sampling; one episode per frame, round-robin over sequences;
  no fallback endpoints; rejected-frame ledger.
- `fixed` endpoint mode (no relocation) for every planner, projection and inflation variant; common manifest across seeds.
- `scripts/r3_rebenchmark.py` with checkpoints C01–C04 and multi-seed tables.

## R4 — exact footprint audit and pre-registered hard set
- Separating-axis (SAT) rectangle/cell intersection, swept-path sampling and SAT-checked bicycle tracking (`radial_tiv/r4_vehicle.py`).
- Hard-set selector from ground-truth geometry only (`radial_tiv/r4_hard.py`, `configs/r4_hard.json`), aborting instead of relaxing
  thresholds; R3/R4 per-episode comparison (`scripts/r4_compare_r3.py`).

## R5 — vehicle-aware lattice planner
- Forward-only kinematic lattice over (x, y, yaw) with ±30°/0° steering primitives and SAT footprint checks (`radial_tiv/r5_lattice.py`).
- Eleven methods on identical endpoints; boundary-exposure episode set selected from ground truth (`radial_tiv/r5_boundary.py`);
  paired sequence-bootstrap differences.

## R6 — ground-truth reference and source audit
- Same lattice on ground-truth occupancy with paired decomposition against R5 (`scripts/r6_gt_vehicle_reference.py`).
- Full-dataset source and pre-processing audit (`scripts/r6_source_preprocessing_audit.py`).
- Provenance-gated FFT-RadNet comparison (`scripts/r6_fftradnet_gate.py`).

## R6.1 — audit fix and failure diagnostics
- Source audit checks the radar input as `H × W × 2C` from the raw FFT and only the label as 256 × 224 (audit version 2; caches of
  version 1 are refused).
- Exact replay and fixed sensitivity variants of the episodes on which the ground-truth lattice fails
  (`scripts/r6_gt_failure_diagnostic.py`); output validator.

## R6.2 — factorial experiment
- 2 × 2 × 2 design (heading bins × blocked map × search cost) on the 300 episodes and three seeds, with replay checks against R5/R6
  (`scripts/r6_2_full_factorial.py`, `scripts/r6_2_validate_outputs.py`).

## R7 — reviewer extensions
- Paired path-length and completion analysis on the R6.2 factorial (`scripts/r7_paired_path_analysis.py`).
- Cell-level false-occupied / false-free audit around start, goal and returned paths with R6.2 replay verification
  (`scripts/r7_spatial_error_audit.py`).
- Per-stage latency measurement, cached-probability and raw-FFT-to-plan modes (`scripts/r7_edge_latency.py`).
- Registered temporal shadow re-planning (`scripts/r7_temporal_registered_replay.py`), FFT-RadNet split-ID export and gated report
  (`scripts/r7_fft_matched_splits.py`, `scripts/r7_fft_matched_report.py`).
- Repository: unused imports and one unused local variable removed from the R7 scripts; outputs unchanged.

## Repository clean-up
- Removed unused imports and two unused local variables; no change to computations (verified by the test suite and by a function-test
  rerun with identical outputs).
- `radial_tiv/vehicle.py`: the early returns of `pure_pursuit_audit` now include `tracker_within_error_limit`, so per-episode CSV
  headers no longer lose this column when the first condition of an episode has no path (previously this could stop the R3
  vehicle-audit summary with a `KeyError`).
- Restart wrappers moved to `scripts/restart/`; per-version notes and non-English guides replaced by this changelog and `README.md`.
