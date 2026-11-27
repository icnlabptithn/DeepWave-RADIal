"""Threshold sweep for eval_map: run evaluation at multiple thr_free values."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady
from radial_edge_nav.src.data.dataloaders import create_loaders
from radial_edge_nav.src.models.unet_small import UNetSmall
from radial_edge_nav.src.utils.metrics import compute_metrics_free_occ


def eval_at_threshold(prob_free_list, gt_free_list, near_rows, thr):
    iou_all, f1_all, prec_all, rec_all = [], [], [], []
    iou_50_all = []
    for pf2, gf2 in zip(prob_free_list, gt_free_list):
        m = compute_metrics_free_occ(pf2, gf2, thr=thr)
        iou_all.append(m["iou_free"])
        f1_all.append(m["f1_occ"])
        prec_all.append(m["precision_occ"])
        rec_all.append(m["recall_occ"])
        m50 = compute_metrics_free_occ(pf2[:near_rows], gf2[:near_rows], thr=thr)
        iou_50_all.append(m50["iou_free"])
    return {
        "thr": float(thr),
        "IoU_free_mean": float(np.mean(iou_all)),
        "F1_occ_mean": float(np.mean(f1_all)),
        "prec_occ_mean": float(np.mean(prec_all)),
        "rec_occ_mean": float(np.mean(rec_all)),
        "IoU_free_0_50m": float(np.mean(iou_50_all)) if iou_50_all else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default="runs/eval_map_sweep")
    ap.add_argument("--thr_list", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--difficult_mode", choices=["easy", "all"], default="all")
    ap.add_argument("--mc_samples", type=int, default=1)
    args = ap.parse_args()

    cfg = json.load(open(args.config, "r", encoding="utf-8"))
    near_range_m = float(cfg.get("eval", {}).get("near_range_m", 50.0))
    H = int(cfg.get("radial_geom", {}).get("H", 256))
    r_max = float(cfg.get("radial_geom", {}).get("r_max_m", 103.0))
    near_rows = int(np.floor((near_range_m / max(1e-6, r_max)) * H))
    near_rows = max(1, min(H, near_rows))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    difficult = (args.difficult_mode == "all")
    ds = RADIalReady(args.data_root, difficult=difficult)
    _, _, test_loader = create_loaders(
        ds,
        batch_train=cfg["train"]["batch_size"],
        batch_eval=cfg["test"]["batch_size"],
        num_workers=cfg.get("num_workers", 4),
        split_mode=cfg.get("split_mode", "sequence"),
        seed=cfg.get("seed", 0),
    )

    ckpt = torch.load(args.ckpt, map_location=args.device)
    in_ch = int(ckpt["in_ch"])
    meta = ckpt.get("model_meta", {})
    base = int(meta.get("base", 32))
    dropout_p = float(meta.get("dropout_p", ckpt.get("dropout_p", 0.0)))
    model = UNetSmall(in_ch=in_ch, base=base, dropout_p=dropout_p).to(args.device)
    model.load_state_dict(ckpt["model"])

    use_mc = (args.mc_samples > 1)
    if use_mc:
        model.train()
    else:
        model.eval()

    prob_free_list = []
    gt_free_list = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            x = batch["radar"].to(args.device).float()
            y_free = batch["free"].to(args.device).float()

            if use_mc:
                samples = []
                for _ in range(args.mc_samples):
                    samples.append(torch.sigmoid(model(x)).cpu().numpy())
                prob_free = np.stack(samples, axis=0).mean(axis=0)
            else:
                prob_free = torch.sigmoid(model(x)).cpu().numpy()

            gt_free = y_free.cpu().numpy()
            for pf, gf in zip(prob_free, gt_free):
                prob_free_list.append(pf[0])
                gt_free_list.append(gf[0].astype(bool))

    rows = []
    for thr in args.thr_list:
        row = eval_at_threshold(prob_free_list, gt_free_list, near_rows, thr)
        rows.append(row)
        print(json.dumps(row))

    result = {
        "_meta": {
            "difficult_mode": args.difficult_mode,
            "mc_samples": args.mc_samples,
            "near_rows": near_rows,
            "ckpt": str(args.ckpt),
        },
        "sweep": rows,
    }
    out_path = out_dir / "sweep_results.json"
    json.dump(result, open(out_path, "w", encoding="utf-8"), indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
