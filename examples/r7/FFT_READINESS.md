# Matched FFT-RadNet preflight (no manufactured comparison)

Use the external FFT-RadNet implementation and an actual checkpoint trained
under the exact DeepWave easy-only train/validation sample manifests. The
original official weights **do not by themselves establish this history**.

1. Export all 1,035 matching RADIal test frame `p_free_XXXXXX.npy` probability
   arrays (256 x 224, finite, in [0,1]); check output semantics (free vs occupied).
2. Supply `examples/r6_fft_provenance_TEMPLATE.json` (filled paths and source commit),
   `examples/r6_fft_training_evidence_TEMPLATE.json` and the real checkpoint,
   source config, train/validation ID files; inspect source preprocessing, number
   of tasks, training resources, and whether train/val subsets truly match.
3. Run C04-v2 on the whole RADIal dataset (PASS, sample-count=0).
4. Run `scripts/r6_fftradnet_gate.py` with `--run-planner`, the R5 and R6 inputs.
   The gate exits 2/BLOCKED without the full provenance and exports no claims.
5. Only if the gate says `PASS_DECLARED_AND_FILE_CHECKED`, run
   `scripts/r7_fft_matched_report.py` on its output. Its comparison identifies
   one FFT checkpoint versus three U-Net seeds, not three independent FFT seeds.

Even the supplied training-evidence JSON is a declared, hash-linked record;
independent verification of the training run may require logs and code review.
Do not describe unmatched official checkpoint inference as a fair head-to-head
training-protocol comparison. For hardware latency, benchmark each trained
model on the same actual device under the same warmup/load and I/O convention.

`r7_fft_matched_splits.py` generates the exact easy train/val and full test
manifests once the C04-v2 source audit passes. Its `get_matching_subset`
function returns indices for a supplied external `FFTRadNet` dataset with
`sample_keys`, suitable for `torch.utils.data.Subset`. The external training
loop MUST use these subsets, save logs and source commit, and serialize a new
checkpoint. This script does not retrain the architecture.
