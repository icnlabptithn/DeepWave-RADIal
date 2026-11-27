#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady
from radial_edge_nav.src.data.dataloaders import create_loaders
from radial_edge_nav.src.models.unet_small import UNetSmall
from radial_edge_nav.src.geom.polar_to_cart import polar_to_cartesian_resample
from radial_edge_nav.src.planning.risk import risk_map
from radial_edge_nav.src.planning.astar import astar_grid


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--mode", choices=["unet", "pred_dir"], default="pred_dir")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--pred_dir", default="")
    ap.add_argument("--pred_kind", choices=["p_free", "p_occ"], default="p_free")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--N", type=int, default=1035) #FULL
    ap.add_argument("--thr_occ", type=float, default=None)
    ap.add_argument("--speed_mps", type=float, default=10.0)
    ap.add_argument("--density_radius", type=int, default=2)
    ap.add_argument("--lambda_risk", type=float, default=2.0)
    args = ap.parse_args()

    cfg = json.load(open(args.config, "r", encoding="utf-8"))
    if args.thr_occ is None:
        args.thr_occ = float(cfg.get("planner", {}).get("thr_occ", 0.5))

    ds = RADIalReady(args.data_root, difficult=True)
    _, _, test_loader = create_loaders(
        ds,
        batch_train=cfg["train"]["batch_size"],
        batch_eval=1,
        num_workers=cfg.get("num_workers", 4),
        split_mode=cfg.get("split_mode", "sequence"),
        seed=cfg.get("seed", 0),
    )

    pred_dir = Path(args.pred_dir).resolve() if args.pred_dir else None

    model = None
    if args.mode == "unet":
        if not args.ckpt:
            raise SystemExit("mode=unet requires --ckpt")
        ckpt = torch.load(args.ckpt, map_location=args.device)
        in_ch = int(ckpt["in_ch"])
        model = UNetSmall(in_ch=in_ch, base=32).to(args.device)
        model.load_state_dict(ckpt["model"])
        model.eval()
    else:
        if pred_dir is None:
            raise SystemExit("mode=pred_dir requires --pred_dir")

    rg = cfg["radial_geom"]
    cg = cfg["cart_geom"]

    times_ms = {"total": [], "infer_or_load": [], "resample": [], "risk": [], "astar": []}

    for i, batch in enumerate(tqdm(test_loader, desc="Bench")):
        if i >= args.N:
            break

        free_polar_gt = batch["free"].numpy()[0, 0].astype(bool)
        occ_polar_gt = (~free_polar_gt).astype(np.float32)

        t0 = time.perf_counter()
        if args.mode == "unet":
            x = batch["radar"].to(args.device).float()
            logits = model(x)
            p_free = torch.sigmoid(logits).cpu().numpy()[0, 0].astype(np.float32)
            p_occ = 1.0 - p_free
        else:
            sid = int(batch["sample_id"][0])
            if args.pred_kind == "p_free":
                p_free = np.load(pred_dir / f"p_free_{sid:06d}.npy").astype(np.float32)
                p_occ = 1.0 - p_free
            else:
                p_occ = np.load(pred_dir / f"p_occ_{sid:06d}.npy").astype(np.float32)
                p_free = 1.0 - p_occ
        t1 = time.perf_counter()

        occ_cart_gt, _, _ = polar_to_cartesian_resample(
            occ_polar_gt, r_max_m=float(rg["r_max_m"]), fov_deg=float(rg["fov_deg"]),
            theta_center_deg=float(rg["theta_center_deg"]),
            x_limits_m=tuple(cg["x_limits_m"]), y_limits_m=tuple(cg["y_limits_m"]),
            resolution_m=float(cg["resolution_m"]), outside_value=float(cg["outside_value"]),
            method="bilinear",
        )
        occ_cart_pred, _, _ = polar_to_cartesian_resample(
            p_occ, r_max_m=float(rg["r_max_m"]), fov_deg=float(rg["fov_deg"]),
            theta_center_deg=float(rg["theta_center_deg"]),
            x_limits_m=tuple(cg["x_limits_m"]), y_limits_m=tuple(cg["y_limits_m"]),
            resolution_m=float(cg["resolution_m"]), outside_value=float(cg["outside_value"]),
            method="bilinear",
        )
        t2 = time.perf_counter()

        occ_bin = (occ_cart_pred >= args.thr_occ).astype(np.uint8)
        R = risk_map(occ_cart_pred.clip(0, 1), speed_mps=args.speed_mps, thr_occ=args.thr_occ,
                     density_radius=args.density_radius, alpha=1.0, beta=1.0, v0=10.0)
        cost_extra = args.lambda_risk * R
        t3 = time.perf_counter()

        H, W = occ_bin.shape
        start = (H - 1, W // 2)
        goal = (0, W // 2)
        path = astar_grid(occ_bin, start=start, goal=goal, cost_extra=cost_extra)
        t4 = time.perf_counter()

        times_ms["infer_or_load"].append((t1 - t0) * 1000.0)
        times_ms["resample"].append((t2 - t1) * 1000.0)
        times_ms["risk"].append((t3 - t2) * 1000.0)
        times_ms["astar"].append((t4 - t3) * 1000.0)
        times_ms["total"].append((t4 - t0) * 1000.0)

    def summarize(arr):
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size == 0:
            return {"mean": 0.0, "p95": 0.0, "max": 0.0}
        return {"mean": float(arr.mean()), "p95": float(np.percentile(arr, 95)), "max": float(arr.max())}

    out = {k: summarize(v) for k, v in times_ms.items()}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
