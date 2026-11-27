# Repair ledger from supplied DeepWave source

| Source area | Source version | Revised behavior | Scientific consequence |
|---|---|---|---|
| `RADIalReady` | Loads camera unnecessarily; uses `np.load(...allow_pickle=True)` | Camera optional/default off, safe NP load, nonfinite validation; unchanged centre crop + resize + real/imag concatenation | Keeps training signal format; reduces overhead and eliminates pickle execution |
| `UNetSmall` | Original 3-stage encoder-decoder | Identical model class/forward path; hyperparameters controlled by YAML | Unlike a new architecture, matches supplied source family |
| `configs/default.json` | 0.5m grid, 8-A*, λ=2, AdamW, BCE+Dice | Paper profile in `configs/paper.yaml`: 0.2m 200×200, 4-A*, λ=1, Adam+BCE | Eliminates protocol confounding; historical `configs/legacy_original.json` retained |
| `polar_to_cart.py` | Bilinear projection drops near-FOV-edge cells because neighbours fall beyond bounds | Original polar-bin-centre convention retained but edge values clamped inside observed FOV; outside FOV occupied | Fixes artificial occupied bands near observation boundary; may alter previously reported numbers |
| `astar.py` | 8-connected default | 4-connected default, revision benchmark uses deterministic 4-A* | Avoids diagonal steps absent from manuscript |
| `risk.py` | Pointwise+speed-density, optional uncertainty term | Revision engine implements Eq. (13), no uncertainty default, explicit component ablations | Separates proposed risk terms and acknowledges speed degeneracy at v=v0 |
| `train_map.py` | Only best/last model weights, no resume optimizer/RNG | New `deepwave_revision.py` with atomic model/optimizer/RNG/batch cursor, training history, strict signature | Real mini-batch-level resume |
| `eval_planner.py` | Entire test by default; endpoints fixed, λ=2 and 8-A* | Fixed 300 episode manifest, GT/pred relocation, same condition sets and paired tests | Comparison becomes auditable and metric definitions aligned |
| `eval_map.py` | Compact aggregate JSON and PR graph | Full held-out test frame table, macro/micro maps, false-free/false-occupied rates, ablation CSV | Supports reviewer safety questions |
| `FFT-RadNet` | External official code/weights required | Existing baseline scripts preserved; new converter to a comparable NPZ cache and separate benchmark outputs | Avoids falsely reporting baseline without external checkpoint |

## External resources not included in this repository

- Valeo RADIal ready-to-use FFT arrays and masks.
- Historic `best.pt` used for Tables I and II.
- Original 300 episode IDs, start/goal coordinates and speed lookup.
- FFT-RadNet checkpoint and original runtime hardware specification.

**Interpretation:** the code recovers the testable manuscript-aligned *protocol*, not the missing historical numerical results. New data must be labelled as rerun measurements.
