# R4 exported CSVs — field dictionary and reporting rules

A complete run creates `R4_output_manifest.csv`: relative path, file bytes, SHA-256. The reproducibility checks bind input inventory metadata and prediction protocol signatures. Result archives that contain only CSV files (without the input NPZ prediction caches) cannot be audited from raw signal through planning.

## Frozen manifests

- `primary episodes.csv` is the **original R3** manifest outside R4 output root (typically `R3_fixed_300_fix1/episodes.csv`). Never copied/modified by R4; SHA-256 pinned.
- `hard_episodes.csv`: independent structural challenge. `direct_chord_blocked_fraction` = GT occupied fraction along straight start--goal chord, `excess_detour_ratio` = GT shortest path / GT Manhattan lower bound − 1; `gt_path_near_obstacle_fraction` = fraction of GT reference A* nodes at most 1.6 m from a GT-occupied cell. `hard_class` = first triggering class; eligibility requires `(chord or detour) and proximity`. `hard_selection_uses_predictions=0`, `hard_selection_uses_GT_reference_path=1`.
- `hard_candidate_audit.csv`, `hard_selection_report.json`: attempted frames, reasons rejected, preregistered JSON, sequence counts and sample size. Failed hard-set selection is an **incomplete run**, not a low-difficulty substitute.

## Core R4 outcome per episode

Each `primary|hard/seed_XXXX/vehicle_R4_per_episode.csv` has one record per **(episode_id, condition_id)**:

| Field | Interpretation |
|---|---|
| `point_safe_success` | Centreline path returned and no GT occupied cell crossed; a point-agent score. |
| `planner_failed`, `planner_failure_reason` | Explicit occupancy-graph failure, not a collision. |
| `initial_pose_valid`, `initial_pose_oob` | Entire initial vehicle rectangle inside GT-free labelled map. |
| `r3_raster_waypoint_hit` | Legacy R3 expanded raster collision at A* waypoints, recomputed using comparable waypoint yaw. |
| `exact_waypoint_hit` | Exact SAT rectangle × occupied square at every waypoint. |
| `exact_swept_hit` | Exact SAT at each sampled interpolated pose along path (<=0.1 m spacing); **not continuously exact**. |
| `r3_vs_exact_waypoint_disagree` | Raster/SAT disagreement with same test locations (diagnostic). |
| `tracker_exact_collision`, `tracker_oob` | Sampled kinematic bicycle collision, out of grid. |
| `tracker_reached`, `tracker_max_error_m`, `tracker_within_error_limit`, `tracker_steer_saturation_steps` | Tracking outcome and vehicle control diagnostics. |
| `vehicle_failure_reason` | Exclusive ordered category: invalid start; planner failure; static waypoint collision; static interpolation collision; tracker collision; timeout/unreached; tracking error; success. |
| `vehicle_safe_success` | One only if path returned, SAT path sweep clear, tracker collision-free/reached/within limit. |

## Summaries

- `vehicle_R4_summary.csv`: `point_safe_success_pct` and `vehicle_safe_success_pct` use **all episodes** as denominator; `vehicle_success_among_returned_pct` and `exact_swept_collision_among_returned_pct` condition on returned paths; `raster_only_n` and `exact_only_n` measure geometry disagreement.
- `all_seed_mean_sd.csv`: separate each scenario (`primary`, `hard`); mean/SD across independent model training seeds. Never mix the structurally conditioned hard set with primary random-looking sample to claim population-level performance.
- `paired_vehicle_differences.csv`: `paired_delta_pp` is paired vehicle-success difference in percentage points. Includes improved and worsened counts; 95% hierarchical bootstrap over sequences then episodes. With few independent sequences these intervals are unstable, and no significance should be asserted from frame-level independence alone.
- `traces/*.csv` and `figures/*.png`: deterministic first N episodes, not cherry-picked successes. Figures contain predicted map/GT, A* route, tracker and sampled vehicle rectangles.
- `R3_vs_R4_vehicle_audit/R3_R4_paired_vehicle_per_episode.csv` and summary: require separate `r4_compare_r3.py`. They quantify *audit-method changes* (raster vs SAT) on exactly matched R3 episodes, not an improvement to the underlying planner.

## Reviewer-ready minimum report

Report for both primary and hard: `N`, independent sequence count, planner failure, centreline-safe-success, SAT waypoint and swept collision, tracker collision, tracking success, vehicle-safe-success, conditional vehicle success among returned, and paired differences/cluster uncertainty. Compare occupancy-only, density, nearest and conservative mapping, and inflation/clearance with fixed endpoints. Disclose fixed initial yaw, vehicle dimensions, controller speed and lack of real dynamic obstacles. If conditional hard set has N < requested, **do not make a result table**.
