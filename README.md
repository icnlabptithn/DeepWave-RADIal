# DeepWave–RADIal: radar free-space mapping and risk-/vehicle-aware local planning

Research code for radar-only free-space estimation on the [Valeo RADIal](https://github.com/valeoai/RADIal) dataset and for
evaluating how the estimated map behaves inside a local motion planner. It was developed to rerun and extend the experiments of a journal
manuscript revision.

This repository contains code, configurations, tests and run instructions only. It contains **no dataset, model weights or
experimental results**.

## What the pipeline does

1. **Perception.** A compact U-Net (`radial_edge_nav.src.models.unet_small.UNetSmall`) maps the RADIal ready-to-use range–azimuth FFT
   (complex, `H × W × C`, real and imaginary parts concatenated into `2C` input channels, no resizing or normalisation) to a polar
   free-space probability map of 256 × 224 (range × azimuth; 103 m, 89.6° field of view). Training uses the DeepWave sequence split
   (`radial_edge_nav/src/data/splits.py`), multi-seed training and mini-batch-level resumable checkpoints.
2. **Interface.** The polar occupancy map is projected onto a Cartesian grid (x ∈ [0, 40] m, y ∈ [−20, 20] m, 0.2 m cells) with
   nearest, bilinear, conservative or max-overlap projection; cells outside the field of view are treated as occupied.
3. **Planning.** Two planner families are evaluated on frozen start/goal episodes:
   - a point-agent 4-connected A* with optional risk costs (occupancy, density, speed, inflation, clearance);
   - a vehicle-aware forward-only kinematic lattice planner (`radial_tiv/r5_lattice.py`) that checks a 4.5 m × 1.8 m rectangular
     footprint with an exact separating-axis test against occupied cells.
4. **Vehicle audit.** Returned paths are checked against ground-truth occupancy along sampled footprints and tracked with a kinematic
   bicycle / pure-pursuit model (offline, static scenes).
5. **Audits.** Source/pre-processing audit of every RADIal frame, ground-truth (GT) reference planning on the same lattice, lattice
   sensitivity diagnostics and a factorial experiment separating the effects of the map, the cost and the heading quantisation.

All vehicle and speed parameters are stated assumptions of the protocol, not measurements of a real vehicle. Results are offline
static-scene diagnostics, not evidence of on-road safety.

## Repository layout

```
deepwave_revision.py       Main CLI: index/split, training, prediction, episodes, benchmark, map metrics, calibration, plots, audit
radial_edge_nav/           Original DeepWave components: RADIalReady loader, UNetSmall, splits, polar-to-Cartesian, A*, risk
radial_tiv/                Revision engine: training, prediction, geometry, planning, benchmarks, vehicle audits, lattice planner
scripts/                   Stage scripts (R3–R7 below), multi-seed driver, FFT-RadNet import/gate
scripts/restart/           Optional systemd / Task Scheduler wrappers for automatic resume after a reboot (edit paths first)
configs/                   paper.yaml (single source of truth), r4_hard.json, r5_vehicle.json, legacy/default JSON
baselines/fftradnet/       FFT-RadNet free-space export and timing scripts (need the external FFTRadNet code and checkpoint)
legacy_scripts/            Original DeepWave scripts, kept for provenance only (not part of the pipeline)
examples/                  Input templates (episode list, speed lookup, registered pairs, FFT-RadNet provenance)
tests/                     Unit and regression tests (synthetic data only)
docs/                      CSV field dictionaries, source-repair ledger, changelog
```

## Requirements

- Python ≥ 3.10, a PyTorch build that matches your CUDA driver (CPU works for all planning stages).
- RADIal **ready-to-use** data (not raw ADC):

```
RADIal/
  labels.csv
  radar_FFT/fft_XXXXXX.npy             complex64 range–azimuth FFT
  radar_Freespace/freespace_XXXXXX.png free-space label (cropped 512×448, resized to 256×224 nearest)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision            # choose the build for your CUDA version
pip install -r requirements.txt          # also installs this package in editable mode
python -m pytest -q
```

## Reproducing the experiments

Global options of `deepwave_revision.py` (`--config`, `--data-root`, `--run-root`, `--device`, `--speed-csv`) must come **before**
the sub-command. Every stage writes to its own output directory and is resumable: rerun the *same* command after an interruption and
completed units are skipped. Each output directory is locked by a `_protocol.json` signature (code, configuration, inputs); if any of
them changes, the program stops and a **new** output directory must be used. Never delete `_protocol.json` to force a resume, and do not
run two processes on the same output directory.

The commands below use these variables:

```bash
DATA=/path/to/RADIal                 # ready-to-use dataset
OUT=/path/to/results                 # all experiment outputs
CFG=configs/paper.yaml
```

### Stage R2 — training, prediction and point-agent benchmark

```bash
python deepwave_revision.py --config $CFG --data-root $DATA --run-root $OUT/paper01 --device cuda check
python -u deepwave_revision.py --config $CFG --data-root $DATA --run-root $OUT/paper01 --device cuda all --n 300 --assumed-speed 10
python -u deepwave_revision.py --config $CFG --data-root $DATA --run-root $OUT/paper01 --device cuda \
    vehicle-audit --episode-csv $OUT/paper01/episodes.csv --endpoint-mode gt --assumed-speed 10 --tracking-speed 3

# Three training seeds sharing the same split and episodes; seed_XXXX/predictions/*.npz is the cache used by every later stage
python -u scripts/run_multiseed.py --data-root $DATA --config $CFG --run-parent $OUT/multiseed --seeds 0 1 2 --device cuda \
    --episode-csv $OUT/paper01/episodes.csv --assumed-speed 10
python scripts/aggregate_multiseed.py --run-parent $OUT/multiseed
```

`all` runs index/split → train → predict → episodes → benchmark → map-eval → calibration → plots → audit. The individual stages
(`check`, `train`, `predict`, `episodes`, `benchmark`, `map-eval`, `calibration`, `plots`, `audit`, `vehicle-audit`,
`temporal-replay`) can also be run separately. `--assumed-speed` is an explicit assumption; provide `--speed-csv` when measured
speeds exist.

### Stage R3 — fixed 300-episode benchmark without endpoint relocation

```bash
python -u scripts/r3_rebenchmark.py --config $CFG --multi-seed-root $OUT/multiseed --out-root $OUT/R3_fixed_300 \
    --n 300 --selection-seed 2026 --assumed-speed 10 --only-episodes   # C01: freeze and validate episodes.csv
python -u scripts/r3_rebenchmark.py --config $CFG --multi-seed-root $OUT/multiseed --out-root $OUT/R3_fixed_300 \
    --n 300 --selection-seed 2026 --assumed-speed 10                   # C02–C04: planners, projections, inflation, vehicle audit
```

Episodes are sampled from ground-truth free space (vehicle footprint valid, 4-connected, ≥ 10 m apart), one per frame, round-robin
over sequences, with no fallback endpoints. The same `episodes.csv` is used by every later stage.

### Stage R4 — exact (SAT) footprint audit and pre-registered hard set

```bash
python -u scripts/r4_vehicle_hard_benchmark.py --config $CFG --multi-seed-root $OUT/multiseed \
    --primary-episodes $OUT/R3_fixed_300/episodes.csv --hard-settings configs/r4_hard.json \
    --out-root $OUT/R4_exact_hard_v1 --assumed-speed 10 --tracking-speed 3 --trace-first 2 --phase prepare   # then --phase all
python scripts/r4_compare_r3.py --r3-root $OUT/R3_fixed_300 --r4-root $OUT/R4_exact_hard_v1 --out $OUT/R3_vs_R4_vehicle_audit
```

If fewer hard episodes than requested satisfy the thresholds, the selector stops with a report and never relaxes them. `--no-hard`
evaluates only the primary set and must use a separate output directory.

### Stage R5 — vehicle-aware lattice planner

```bash
python -u scripts/r5_vehicle_aware_benchmark.py --config $CFG --r5-settings configs/r5_vehicle.json \
    --multi-seed-root $OUT/multiseed --primary-episodes $OUT/R3_fixed_300/episodes.csv \
    --out-root $OUT/R5_vehicle_boundary_v1 --phase prepare      # then --phase all (evaluate + report)
```

Eleven methods (uniform, occupancy, density, clearance, nearest, max-overlap, extra margins 0.2/0.4/0.6 m, thresholds 0.3/0.6) share
the same lattice, endpoints and seeds; a 60-episode boundary-exposure set is selected from ground truth only. `--limit N` is for
function tests in a separate directory.

### Stage R6 — GT reference, source audit and FFT-RadNet gate

```bash
python -u scripts/r6_gt_vehicle_reference.py --config $CFG --r5-settings configs/r5_vehicle.json \
    --multi-seed-root $OUT/multiseed --primary-episodes $OUT/R3_fixed_300/episodes.csv \
    --r5-results $OUT/R5_vehicle_boundary_v1 --out-root $OUT/R6_GT_lattice_v1 --phase all

python -u scripts/r6_source_preprocessing_audit.py --config $CFG --data-root $DATA --multi-seed-root $OUT/multiseed \
    --sample-index $OUT/multiseed/seed_0000/index/sample_index.csv \
    --out-root $OUT/R6_source_audit_v2 --sample-count 0 --verify-checkpoints
```

The source audit checks every frame: raw FFT shape and dtype, `2C` real/imaginary input channels against the model profile, label
transform, ground truth in each prediction cache, checkpoint hashes and sequence disjointness of the splits.

`scripts/r6_fftradnet_gate.py` runs an FFT-RadNet comparison **only** when a real checkpoint, its configuration and commit, the logged
train/validation sample lists and a `p_free` export for the same test frames are supplied (templates in `examples/`). Otherwise it
writes a `BLOCKED` status and produces no comparison table.

### Stage R6.1 — diagnostics of GT-lattice failures

```bash
python -u scripts/r6_gt_failure_diagnostic.py --r6-results $OUT/R6_GT_lattice_v1 \
    --primary-episodes $OUT/R3_fixed_300/episodes.csv --multi-seed-root $OUT/multiseed \
    --config $CFG --r5-settings configs/r5_vehicle.json --out-root $OUT/R6_GT_failure_diagnostic_v1 --phase all
python scripts/r6_validate_patch_outputs.py --audit-dir $OUT/R6_source_audit_v2 \
    --diagnostic-root $OUT/R6_GT_failure_diagnostic_v1 --require-full --require-checkpoints --require-rerun \
    --report $OUT/R6_1_output_validation.json
```

Episodes on which the GT lattice returns no path are replayed exactly and under fixed sensitivity variants (finer position bins,
finer heading bins, shorter primitives, combined, predicted cost on the GT map).

### Stage R6.2 — 2 × 2 × 2 factorial on the 300 episodes

```bash
COMMON="--config $CFG --r5-settings configs/r5_vehicle.json --primary-episodes $OUT/R3_fixed_300/episodes.csv \
  --multi-seed-root $OUT/multiseed --r5-results $OUT/R5_vehicle_boundary_v1 --r6-results $OUT/R6_GT_lattice_v1"
python -u scripts/r6_2_full_factorial.py $COMMON --out-root $OUT/R6_2_full_300_v1 --phase all
python scripts/r6_2_validate_outputs.py --out-root $OUT/R6_2_full_300_v1 --require-replay
```

Factors: heading bins (32 / 64) × blocked map (GT / predicted) × search cost (uniform / predicted occupancy). The 32-bin cells are
replayed against the R5 and R6 outputs and the run stops if they disagree.

### Stage R7 — reviewer extensions

```bash
# Paired path lengths and completion outcomes from the R6.2 outputs
python -u scripts/r7_paired_path_analysis.py --r6-2-results $OUT/R6_2_full_300_v1 \
    --primary-episodes $OUT/R3_fixed_300/episodes.csv --out-root $OUT/R7_path_lengths_v1 --bootstrap-draws 2000

# Cell-level map errors around the start, goal and returned path (replays and verifies one R6.2 arm)
python -u scripts/r7_spatial_error_audit.py --primary-episodes $OUT/R3_fixed_300/episodes.csv --multi-seed-root $OUT/multiseed \
    --r6-2-results $OUT/R6_2_full_300_v1 --config $CFG --r5-settings configs/r5_vehicle.json \
    --heading-bins 32 --cost pred_occ --out-root $OUT/R7_spatial_32_occ          # use a new directory for --heading-bins 64

# Latency on the machine that runs the command (label the hardware honestly)
python -u scripts/r7_edge_latency.py --primary-episodes $OUT/R3_fixed_300/episodes.csv \
    --prediction-dir $OUT/multiseed/seed_0000/predictions --hardware-label "DEVICE NAME" \
    --out-root $OUT/R7_latency_cached --warmup 3 --repeats 3                    # cached probabilities -> plan
python -u scripts/r7_edge_latency.py --primary-episodes $OUT/R3_fixed_300/episodes.csv \
    --prediction-dir $OUT/multiseed/seed_0000/predictions --checkpoint $OUT/multiseed/seed_0000/checkpoints/best.pt \
    --data-root $DATA --device cuda:0 --hardware-label "DEVICE NAME" \
    --out-root $OUT/R7_latency_inference --warmup 5 --repeats 5                 # raw FFT -> U-Net -> plan

# Sample-ID lists for training FFT-RadNet externally under the same split
python -u scripts/r7_fft_matched_splits.py --source-audit-dir $OUT/R6_source_audit_v2 --out-root $OUT/R7_fft_split_ids
```

- Path lengths are compared only when both arms return a path; one-sided successes and joint failures are reported separately. Because
  the goal tolerance is 0.8 m, the normalised length (path length / start–goal distance) can be below 1.
- `r7_edge_latency.py` synchronises CUDA, checks the checkpoint output against the same-seed cache and reports mean, median, p95, p99 and
  max per stage. It does not measure sensor acquisition, communication, actuation, power or thermal behaviour; a workstation measurement is
  not an embedded edge measurement.
- `r7_fft_matched_report.py` analyses an FFT-RadNet comparison only after `r6_fftradnet_gate.py` has passed; see
  `examples/r7/FFT_READINESS.md`. Exporting split IDs does not establish how an existing FFT-RadNet checkpoint was trained.
- `r7_temporal_registered_replay.py` performs time-indexed shadow re-planning (previous map rigidly warped to the current frame) and needs
  externally measured timestamps and registered radar/vehicle world poses (`examples/r7/registered_temporal_manifest_TEMPLATE.csv`); the
  RADIal ready-to-use release does not provide them. It is not a closed-loop driving test.

## Checkpoints, outputs and interpretation

- Each stage writes numbered checkpoint receipts (`checkpoint_0N*.json`), per-episode or per-frame part files that act as resume units,
  summary CSVs and an output SHA-256 manifest. Field definitions: `docs/CSV_FIELDS_R4.md`, `docs/CSV_FIELDS_R5.md`.
- Paired comparisons use the same episode, seed and endpoints; confidence intervals are bootstrapped over test sequences. With only four
  test sequences these intervals are exploratory.
- A planner that returns no path on a finite, quantised lattice does not prove that no physical trajectory exists.
- `vehicle_safe_success` is an offline indicator (sampled footprint, kinematic tracking, goal reached), not a crash probability.
- Ground-truth-based episode selection is an oracle-assisted evaluation protocol, not a deployable endpoint selector.

`docs/SOURCE_REPAIRS.md` lists the changes made to the original DeepWave source, and `docs/CHANGELOG.md` summarises the revision stages.

## Data and acknowledgements

RADIal is released by Valeo.ai (Rebut et al., "Raw High-Definition Radar for Multi-Task Learning", CVPR 2022); obtain it from the
official repository and follow its licence. FFT-RadNet code and checkpoints are external and are not redistributed here.
