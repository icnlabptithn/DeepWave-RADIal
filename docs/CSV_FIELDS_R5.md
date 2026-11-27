# R5 output schema and checkpoints

All files are created inside the chosen **new** `--out-root`. Never mix R5 and R3/R4 result directories.

| Checkpoint | File / pattern | Contents / acceptance |
|---|---|---|
| C01 | `_protocol.json` | SHA256 source, `paper.yaml`, R5 settings, primary manifest, and prediction input inventory. Refuses stale protocol. |
| C01 | `checkpoint_01.json` | R3 primary manifest validated; R5 boundary manifest either 60 valid or run stops. |
| C01 | `boundary_episodes.csv` | 60 distinct non-primary frames selected from GT geometry only, original start/goal coordinates, sequence, near-boundary metrics. |
| C01 | `boundary_selection_audit.csv` | Accepted/rejected source frames and selection reasons. |
| C01 | `boundary_selection_report.json` | Frozen thresholds, counts and sequence distribution, provenance and exploratory-status warning. |
| C02 | `<scenario>/seed_####/episode_parts/<episode_id>.csv` | Each episode × 11 methods; atomically committed; restart skips valid completed parts. |
| C02 | `<scenario>/seed_####/per_episode.csv` | Merged method outcomes for a single seed + scenario; 300×11 or 60×11 rows. |
| C02 | `<scenario>/seed_####/checkpoint_02.json` | Validated completion per seed. |
| C02 | `<scenario>/seed_####/traces/*.csv` | First 2 episodes per seed/method, vehicle-aware reference + bicycle tracking traces. |
| C02 | `<scenario>/seed_####/figures/*.png` | GT and predicted occupancy with real finite footprint sampled along reference. |
| C03 | `R5_per_episode_all.csv` | Full paired results (3 seeds × [300+60] × 11 = **11,880** rows if complete). |
| C03 | `R5_summary_by_seed.csv` | Planner failure, GT footprint collision, vehicle-safe-success, search effort, path length. |
| C03 | `R5_summary_by_sequence.csv` | Sequence-specific results to examine heterogeneity. |
| C03 | `R5_summary_by_difficulty.csv` | R3 difficulty strata when present; empty if annotation unavailable. |
| C03 | `R5_multiseed_mean_sd.csv` | Mean and SD over 3 seeds (same sequences). |
| C03 | `R5_paired_sequence_bootstrap.csv` | Paired `vehicle_safe_success` difference vs uniform vehicle-aware planning, 95% CI by sequence cluster. |
| C03 | `R5_audit.csv` | No duplicates; expected episode/method row count per scenario and seed. |
| C03 | `checkpoint_03.json` | Aggregate counts/validation. |
| C03 | `R5_output_sha256.csv` | Output file byte counts and SHA256; do not include itself. |

Important fields in `per_episode`: `episode_id`, `frame_id`, `sequence_id`, `method`, `projection`, `policy`, `threshold`, `extra_margin_m`, `planner_failed`, `failed_reason`, `vehicle_safe_success`, `reference_sampled_footprint_collision`, `tracker_collision`, `tracker_reached`, `tracker_within_error`, `tracker_max_error_m`, `goal_error_m`, `search_expansions`, `search_ms`, `projection_ms`.

`vehicle_safe_success=1` means a path was found, its sampled GT footprint tests passed, the bicycle tracker reached the goal, sampled tracker poses passed GT footprint collision tests, and maximum cross-track error met the configured limit. This is **an offline test result**, not a probability of avoiding a real traffic collision.
