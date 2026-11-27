#!/usr/bin/env python3
"""Measure end-to-end cycle time for the FFTRadNet pipeline.

Stages measured:
  T_infer  – FFTRadNet forward pass (GPU-synced)
  T_proj   – polar_to_cartesian_resample for gt + pred
  T_risk   – risk_map()
  T_plan   – astar_grid()
  T_total  – sum of the four stages above

Output: JSON to stdout (mean / p95 / max for each stage, in ms).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# ── make FFTRadNet importable ────────────────────────────────────────────────
THIS = Path(__file__).resolve()
REPO_ROOT = THIS.parents[2]
FFTRADNET_ROOT = REPO_ROOT / "RADIal" / "FFTRadNet"
sys.path.insert(0, str(FFTRADNET_ROOT))

from model.FFTRadNet import FFTRadNet          # noqa: E402
from dataset.dataset import RADIal             # noqa: E402
from dataset.dataloader import Sequences       # noqa: E402

from radial_edge_nav.src.geom.polar_to_cart import polar_to_cartesian_resample  # noqa: E402
from radial_edge_nav.src.planning.risk import risk_map                           # noqa: E402
from radial_edge_nav.src.planning.astar import astar_grid                        # noqa: E402

# ── RADIal standard geometry (matches configs/default.json) ──────────────────
_RADIAL_GEOM = dict(r_max_m=103.0, fov_deg=89.6, theta_center_deg=0.0)
_CART_GEOM = dict(
    x_limits_m=(0.0, 50.0),
    y_limits_m=(-50.0, 50.0),
    resolution_m=0.5,
    outside_value=1.0,
)


def seq_split_indices(dataset: RADIal, split: str):
    """Return dataset indices for the requested split using the official Sequences lists."""
    dict_index_to_keys = {int(s): i for i, s in enumerate(dataset.sample_keys)}

    def _collect(seq_names):
        ids = []
        for seq in seq_names:
            idx = np.where(dataset.labels[:, 14] == seq)[0]
            if len(idx) > 0:
                ids.append(dataset.labels[idx, 0])
        return np.unique(np.concatenate(ids)).astype(int).tolist() if ids else []

    val_sids = _collect(Sequences["Validation"])
    test_sids = _collect(Sequences["Test"])

    val_idx = [dict_index_to_keys[s] for s in val_sids if s in dict_index_to_keys]
    test_idx = [dict_index_to_keys[s] for s in test_sids if s in dict_index_to_keys]

    if split == "val":
        return val_idx
    if split == "test":
        return test_idx
    # train = all − (val ∪ test)
    excluded = set(val_idx) | set(test_idx)
    return [i for i in range(len(dataset)) if i not in excluded]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Benchmark FFTRadNet end-to-end cycle time")
    ap.add_argument("--data_root", required=True, type=str,
                    help="RADIal dataset root (contains labels.csv, radar_FFT/, …)")
    ap.add_argument("--checkpoint", required=True, type=str,
                    help="Path to FFTRadNet .pth checkpoint")
    ap.add_argument("--config",
                    default=str(FFTRADNET_ROOT / "config" / "config_FFTRadNet_192_56.json"),
                    type=str, help="FFTRadNet JSON config (model arch + dataset statistics)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--N", type=int, default=1035, help="Number of test samples to benchmark")
    ap.add_argument("--speed_mps", type=float, default=10.0)
    ap.add_argument("--density_radius", type=int, default=2)
    ap.add_argument("--lambda_risk", type=float, default=2.0)
    ap.add_argument("--thr_occ", type=float, default=0.5)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")

    cfg = json.load(open(args.config, "r", encoding="utf-8"))
    cfg["dataset"]["root_dir"] = str(Path(args.data_root).resolve())

    # ── Dataset ──────────────────────────────────────────────────────────────
    dataset = RADIal(
        root_dir=cfg["dataset"]["root_dir"],
        statistics=cfg["dataset"]["statistics"],
        encoder=None,
        difficult=True,
    )
    indices = seq_split_indices(dataset, "test")
    if args.N and args.N > 0:
        indices = indices[: args.N]

    # ── Model ─────────────────────────────────────────────────────────────────
    net = FFTRadNet(
        blocks=cfg["model"]["backbone_block"],
        mimo_layer=cfg["model"]["MIMO_output"],
        channels=cfg["model"]["channels"],
        regression_layer=2,
        detection_head=cfg["model"]["DetectionHead"],
        segmentation_head=cfg["model"]["SegmentationHead"],
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw_sd = ckpt["net_state_dict"]
    remapped = {}
    for k, v in raw_sd.items():
        if k.startswith("backbone.preproc."):
            k = "FPN.pre_enc." + k[len("backbone.preproc."):]
        elif k.startswith("backbone."):
            k = "FPN." + k[len("backbone."):]
        elif k.startswith("RAmap_header."):
            k = "RA_decoder." + k[len("RAmap_header."):]
        remapped[k] = v
    net.load_state_dict(remapped)
    net.eval()

    rg = _RADIAL_GEOM
    cg = _CART_GEOM

    times_ms = {"T_infer": [], "T_proj": [], "T_risk": [], "T_plan": [], "T_total": []}

    for di in tqdm(indices, desc="Bench", total=len(indices)):
        radar_fft, gt_free, _, _, _ = dataset[di]

        occ_polar_gt = (~gt_free).astype(np.float32)

        x = torch.from_numpy(radar_fft).permute(2, 0, 1).unsqueeze(0).float().to(device)

        # ── T_infer ──────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        out = net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        p_free = torch.sigmoid(out["Segmentation"])[0, 0].detach().cpu().numpy().astype(np.float32)
        p_occ = 1.0 - p_free

        # ── T_proj ───────────────────────────────────────────────────────────
        t2 = time.perf_counter()
        polar_to_cartesian_resample(
            occ_polar_gt,
            r_max_m=rg["r_max_m"], fov_deg=rg["fov_deg"],
            theta_center_deg=rg["theta_center_deg"],
            x_limits_m=cg["x_limits_m"], y_limits_m=cg["y_limits_m"],
            resolution_m=cg["resolution_m"], outside_value=cg["outside_value"],
            method="bilinear",
        )
        occ_cart_pred, _, _ = polar_to_cartesian_resample(
            p_occ,
            r_max_m=rg["r_max_m"], fov_deg=rg["fov_deg"],
            theta_center_deg=rg["theta_center_deg"],
            x_limits_m=cg["x_limits_m"], y_limits_m=cg["y_limits_m"],
            resolution_m=cg["resolution_m"], outside_value=cg["outside_value"],
            method="bilinear",
        )
        t3 = time.perf_counter()

        # ── T_risk ───────────────────────────────────────────────────────────
        occ_bin = (occ_cart_pred >= args.thr_occ).astype(np.uint8)
        R = risk_map(occ_cart_pred.clip(0, 1), speed_mps=args.speed_mps, thr_occ=args.thr_occ,
                     density_radius=args.density_radius, alpha=1.0, beta=1.0, v0=10.0)
        cost_extra = args.lambda_risk * R
        t4 = time.perf_counter()

        # ── T_plan ───────────────────────────────────────────────────────────
        H, W = occ_bin.shape
        start = (H - 1, W // 2)
        goal = (0, W // 2)
        astar_grid(occ_bin, start=start, goal=goal, cost_extra=cost_extra)
        t5 = time.perf_counter()

        times_ms["T_infer"].append((t1 - t0) * 1000.0)
        times_ms["T_proj"].append((t3 - t2) * 1000.0)
        times_ms["T_risk"].append((t4 - t3) * 1000.0)
        times_ms["T_plan"].append((t5 - t4) * 1000.0)
        times_ms["T_total"].append((t1 - t0 + t3 - t2 + t4 - t3 + t5 - t4) * 1000.0)

    def summarize(arr):
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size == 0:
            return {"mean": 0.0, "p95": 0.0, "max": 0.0}
        return {"mean": float(arr.mean()), "p95": float(np.percentile(arr, 95)), "max": float(arr.max())}

    out = {k: summarize(v) for k, v in times_ms.items()}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
