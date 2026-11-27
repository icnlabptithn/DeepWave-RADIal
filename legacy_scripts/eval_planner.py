import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady
from radial_edge_nav.src.data.dataloaders import create_loaders
from radial_edge_nav.src.models.unet_small import UNetSmall
from radial_edge_nav.src.geom.polar_to_cart import polar_to_cartesian_resample
from radial_edge_nav.src.planning.risk import risk_map
from radial_edge_nav.src.planning.astar import astar_grid


def nearest_free_cell(free: np.ndarray, yx: tuple[int, int], max_r: int = 30):
    H, W = free.shape
    y0, x0 = yx
    if 0 <= y0 < H and 0 <= x0 < W and free[y0, x0]:
        return (y0, x0)
    for r in range(1, max_r + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                y, x = y0 + dy, x0 + dx
                if 0 <= y < H and 0 <= x < W and free[y, x]:
                    return (y, x)
    return None


def path_length_m(path, resolution_m: float):
    if path is None or len(path) < 2:
        return 0.0
    dist = 0.0
    for (y0, x0), (y1, x1) in zip(path[:-1], path[1:]):
        dy = y1 - y0
        dx = x1 - x0
        dist += (dy * dy + dx * dx) ** 0.5
    return float(dist) * float(resolution_m)


def enable_mc_dropout(model: torch.nn.Module):
    for m in model.modules():
        if isinstance(m, nn.Dropout2d):
            m.train()


def build_model_from_ckpt(ckpt, device: str):
    in_ch = int(ckpt["in_ch"])
    meta = ckpt.get("model_meta", {})
    cfg = ckpt.get("cfg", {}) if isinstance(ckpt.get("cfg", {}), dict) else {}
    base = int(meta.get("base", cfg.get("model", {}).get("base", 32)))
    dropout_p = float(meta.get("dropout_p", cfg.get("model", {}).get("dropout_p", 0.0)))
    model = UNetSmall(in_ch=in_ch, base=base, dropout_p=dropout_p).to(device)
    model.load_state_dict(ckpt["model"])
    return model, base, dropout_p


def predict_with_uncertainty(model, x, mc_samples: int):
    if mc_samples <= 1:
        logits = model(x)
        p_free = torch.sigmoid(logits)
        u_free = p_free * (1.0 - p_free)
        return p_free, u_free

    preds = []
    model.eval()
    enable_mc_dropout(model)
    with torch.no_grad():
        for _ in range(mc_samples):
            preds.append(torch.sigmoid(model(x)).detach())
    preds = torch.stack(preds, dim=0)
    mean_p = preds.mean(dim=0)
    var_p = preds.var(dim=0, unbiased=False)
    model.eval()
    return mean_p, var_p


def summarize(stats, n_gt_skip: int = 0):
    summary = {}
    for k, v in stats.items():
        N = max(1, v["N"])
        summary[k] = {
            "N": int(v["N"]),
            "fail_rate": float(v["fail"] / N),
            "collision_rate": float(v["collision"] / N),
            "type1_rate": float(v["type1"] / N),
            "type2_rate": float(v["type2"] / N),
            "n_type1": int(v["type1"]),
            "avg_path_m": float(np.mean(v["path_m"])) if v["path_m"] else 0.0,
        }
    summary["_gt_skip"] = {"n_gt_skip": n_gt_skip}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--episodes", type=int, default=0, help="0 = all samples")
    ap.add_argument("--speed_mps", type=float, default=None)
    ap.add_argument("--lambda_risk", type=float, default=None)
    ap.add_argument("--density_radius", type=int, default=None)
    ap.add_argument("--thr_occ", type=float, default=None)
    ap.add_argument("--gamma_unc", type=float, default=None)
    ap.add_argument("--mc_samples", type=int, default=None)
    ap.add_argument("--difficult_mode", choices=["easy", "all"], default="all")
    ap.add_argument("--speed_lookup", default="", help="CSV with sample_id,sequence,speed_mps")
    ap.add_argument("--reloc_mode", choices=["gt", "pred"], default="gt",
                    help="Free map used for start/goal relocation: gt=oracle, pred=predicted")
    ap.add_argument("--out_dir", default="runs/eval_planner")
    args = ap.parse_args()

    cfg = json.load(open(args.config, "r", encoding="utf-8"))
    planner_cfg = cfg.get("planner", {})
    unc_cfg = cfg.get("uncertainty", {})

    args.thr_occ = float(planner_cfg.get("thr_occ", 0.5)) if args.thr_occ is None else float(args.thr_occ)
    args.lambda_risk = float(planner_cfg.get("lambda_risk", 2.0)) if args.lambda_risk is None else float(args.lambda_risk)
    args.density_radius = int(planner_cfg.get("density_radius", 2)) if args.density_radius is None else int(args.density_radius)
    args.speed_mps = float(planner_cfg.get("speed_mps", 10.0)) if args.speed_mps is None else float(args.speed_mps)
    args.gamma_unc = float(planner_cfg.get("gamma_unc", 0.0)) if args.gamma_unc is None else float(args.gamma_unc)
    mc_samples = int(unc_cfg.get("mc_samples", 1)) if args.mc_samples is None else int(args.mc_samples)

    speed_lut: dict[int, float] = {}
    if args.speed_lookup:
        with open(args.speed_lookup, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                speed_lut[int(row["sample_id"])] = float(row["speed_mps"])
        print(f"Loaded speed lookup: {len(speed_lut)} entries")

    start_xy = tuple(planner_cfg.get("start_xy_m", [2.0, 0.0]))
    goal_xy = tuple(planner_cfg.get("goal_xy_m", [45.0, 0.0]))
    start_max_r = int(planner_cfg.get("start_relocate_max_r", 40))
    goal_max_r = int(planner_cfg.get("goal_relocate_max_r", 60))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = RADIalReady(args.data_root, difficult=(args.difficult_mode == "all"))
    _, _, test_loader = create_loaders(
        ds,
        batch_train=cfg["train"]["batch_size"],
        batch_eval=1,
        num_workers=cfg.get("num_workers", 4),
        split_mode=cfg.get("split_mode", "sequence"),
        seed=cfg.get("seed", 0),
    )

    ckpt = torch.load(args.ckpt, map_location=args.device)
    model, base, dropout_p = build_model_from_ckpt(ckpt, device=args.device)
    model.eval()

    rg = cfg["radial_geom"]
    cg = cfg["cart_geom"]
    resolution_m = float(cg["resolution_m"])
    xmin, xmax = cg["x_limits_m"]
    ymin, ymax = cg["y_limits_m"]

    def xy_to_ixy(x, y):
        ix = int(np.floor((x - (xmin + 0.5 * resolution_m)) / resolution_m + 0.5))
        iy = int(np.floor((y - (ymin + 0.5 * resolution_m)) / resolution_m + 0.5))
        return iy, ix

    def _empty_stats():
        return {"N": 0, "fail": 0, "collision": 0, "type1": 0, "type2": 0, "path_m": []}

    stats = {
        "P0_GT_Astar": _empty_stats(),
        "P1_Pred_Astar": _empty_stats(),
        "P2_Pred_DensityRisk": _empty_stats(),
        "P3_Pred_DensitySpeedRisk": _empty_stats(),
    }
    if args.gamma_unc > 0.0 or mc_samples > 1:
        stats["P4_Pred_DensityUncertaintyRisk"] = _empty_stats()
        stats["P5_Pred_DensitySpeedUncertaintyRisk"] = _empty_stats()
    n_gt_skip = 0

    def eval_one(policy_name, occ_cart, free_cart_gt, cost_extra, free_reloc=None, b_pred=None):
        if free_reloc is None:
            free_reloc = free_cart_gt
        s_yx = xy_to_ixy(float(start_xy[0]), float(start_xy[1]))
        g_yx = xy_to_ixy(float(goal_xy[0]), float(goal_xy[1]))
        s = nearest_free_cell(free_reloc, s_yx, max_r=start_max_r)
        g = nearest_free_cell(free_reloc, g_yx, max_r=goal_max_r)
        stats[policy_name]["N"] += 1
        if s is None or g is None:
            stats[policy_name]["fail"] += 1
            stats[policy_name]["type1"] += 1
            return
        path = astar_grid(occ_cart.astype(bool), s, g, cost_extra=cost_extra, connectivity=8)
        if path is None:
            stats[policy_name]["fail"] += 1
            if b_pred is not None and (b_pred[s[0], s[1]] == 1 or b_pred[g[0], g[1]] == 1):
                stats[policy_name]["type1"] += 1
            else:
                stats[policy_name]["type2"] += 1
            return
        gt_occ = np.logical_not(free_cart_gt)
        coll = any(gt_occ[y, x] for (y, x) in path)
        if coll:
            stats[policy_name]["collision"] += 1
        Lm = path_length_m(path, resolution_m=resolution_m)
        stats[policy_name]["path_m"].append(Lm)

    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc="Planning")):
            if args.episodes > 0 and i >= args.episodes:
                break

            sid = int(batch["sample_id"][0])
            sample_speed = speed_lut.get(sid, args.speed_mps)

            free_polar_gt = batch["free"].numpy()[0, 0].astype(bool)
            occ_polar_gt = (~free_polar_gt).astype(np.float32)

            x = batch["radar"].to(args.device).float()
            p_free_t, u_free_t = predict_with_uncertainty(model, x, mc_samples=mc_samples)
            p_free = p_free_t.cpu().numpy()[0, 0].astype(np.float32)
            u_free = u_free_t.cpu().numpy()[0, 0].astype(np.float32)
            p_occ = 1.0 - p_free
            u_occ = u_free

            occ_cart_gt, _, _ = polar_to_cartesian_resample(
                occ_polar_gt,
                r_max_m=float(rg["r_max_m"]), fov_deg=float(rg["fov_deg"]),
                theta_center_deg=float(rg["theta_center_deg"]),
                x_limits_m=tuple(cg["x_limits_m"]), y_limits_m=tuple(cg["y_limits_m"]),
                resolution_m=float(cg["resolution_m"]), outside_value=float(cg["outside_value"]),
                method="bilinear",
            )
            occ_cart_pred, _, _ = polar_to_cartesian_resample(
                p_occ,
                r_max_m=float(rg["r_max_m"]), fov_deg=float(rg["fov_deg"]),
                theta_center_deg=float(rg["theta_center_deg"]),
                x_limits_m=tuple(cg["x_limits_m"]), y_limits_m=tuple(cg["y_limits_m"]),
                resolution_m=float(cg["resolution_m"]), outside_value=float(cg["outside_value"]),
                method="bilinear",
            )
            u_cart_pred, _, _ = polar_to_cartesian_resample(
                u_occ,
                r_max_m=float(rg["r_max_m"]), fov_deg=float(rg["fov_deg"]),
                theta_center_deg=float(rg["theta_center_deg"]),
                x_limits_m=tuple(cg["x_limits_m"]), y_limits_m=tuple(cg["y_limits_m"]),
                resolution_m=float(cg["resolution_m"]), outside_value=0.0,
                method="bilinear",
            )

            free_cart_gt = (occ_cart_gt < 0.5)
            free_cart_pred = (occ_cart_pred < args.thr_occ)
            free_reloc = free_cart_gt if args.reloc_mode == "gt" else free_cart_pred

            occ0 = (occ_cart_gt >= 0.5).astype(np.uint8)

            # Skip episodes where GT itself has no valid path
            s_yx_raw = xy_to_ixy(float(start_xy[0]), float(start_xy[1]))
            g_yx_raw = xy_to_ixy(float(goal_xy[0]), float(goal_xy[1]))
            s_gt_chk = nearest_free_cell(free_cart_gt, s_yx_raw, max_r=start_max_r)
            g_gt_chk = nearest_free_cell(free_cart_gt, g_yx_raw, max_r=goal_max_r)
            if s_gt_chk is None or g_gt_chk is None:
                n_gt_skip += 1
                continue
            gt_path_chk = astar_grid(occ0.astype(bool), s_gt_chk, g_gt_chk, cost_extra=None, connectivity=8)
            if gt_path_chk is None:
                n_gt_skip += 1
                continue

            eval_one("P0_GT_Astar", occ0, free_cart_gt, cost_extra=None)

            occ1 = (occ_cart_pred >= args.thr_occ).astype(np.uint8)
            eval_one("P1_Pred_Astar", occ1, free_cart_gt, cost_extra=None, free_reloc=free_reloc, b_pred=occ1)

            R2 = risk_map(
                occ_cart_pred.clip(0, 1), speed_mps=10.0, u_occ=None, thr_occ=args.thr_occ,
                density_radius=args.density_radius, alpha=1.0, beta=1.0, gamma=0.0, v0=10.0,
            )
            eval_one("P2_Pred_DensityRisk", occ1, free_cart_gt, cost_extra=args.lambda_risk * R2, free_reloc=free_reloc, b_pred=occ1)

            R3 = risk_map(
                occ_cart_pred.clip(0, 1), speed_mps=sample_speed, u_occ=None, thr_occ=args.thr_occ,
                density_radius=args.density_radius, alpha=1.0, beta=1.0, gamma=0.0, v0=10.0,
            )
            eval_one("P3_Pred_DensitySpeedRisk", occ1, free_cart_gt, cost_extra=args.lambda_risk * R3, free_reloc=free_reloc, b_pred=occ1)

            if "P4_Pred_DensityUncertaintyRisk" in stats:
                R4 = risk_map(
                    occ_cart_pred.clip(0, 1), speed_mps=0.0, u_occ=u_cart_pred.clip(0, 1), thr_occ=args.thr_occ,
                    density_radius=args.density_radius, alpha=1.0, beta=1.0, gamma=args.gamma_unc, v0=10.0,
                )
                eval_one("P4_Pred_DensityUncertaintyRisk", occ1, free_cart_gt, cost_extra=args.lambda_risk * R4, free_reloc=free_reloc, b_pred=occ1)

                R5 = risk_map(
                    occ_cart_pred.clip(0, 1), speed_mps=sample_speed, u_occ=u_cart_pred.clip(0, 1), thr_occ=args.thr_occ,
                    density_radius=args.density_radius, alpha=1.0, beta=1.0, gamma=args.gamma_unc, v0=10.0,
                )
                eval_one("P5_Pred_DensitySpeedUncertaintyRisk", occ1, free_cart_gt, cost_extra=args.lambda_risk * R5, free_reloc=free_reloc, b_pred=occ1)

    summary = summarize(stats, n_gt_skip=n_gt_skip)
    summary["_meta"] = {
        "thr_occ": float(args.thr_occ),
        "lambda_risk": float(args.lambda_risk),
        "density_radius": int(args.density_radius),
        "speed_mps": float(args.speed_mps),
        "gamma_unc": float(args.gamma_unc),
        "mc_samples": int(mc_samples),
        "start_xy_m": [float(start_xy[0]), float(start_xy[1])],
        "goal_xy_m": [float(goal_xy[0]), float(goal_xy[1])],
        "reloc_mode": args.reloc_mode,
        "difficult_mode": args.difficult_mode,
        "model_base": int(base),
        "dropout_p": float(dropout_p),
        "ckpt": str(args.ckpt),
    }

    print(json.dumps(summary, indent=2))
    json.dump(summary, open(out_dir / "planner_metrics.json", "w", encoding="utf-8"), indent=2)
    print("Saved:", out_dir / "planner_metrics.json")


if __name__ == "__main__":
    main()
