import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady
from radial_edge_nav.src.data.dataloaders import create_loaders
from radial_edge_nav.src.models.unet_small import UNetSmall
from radial_edge_nav.src.utils.metrics import compute_metrics_free_occ, pr_curve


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


def expected_calibration_error(prob_occ: np.ndarray, gt_occ: np.ndarray, n_bins: int = 10):
    prob_occ = prob_occ.astype(np.float32).reshape(-1)
    gt_occ = gt_occ.astype(np.float32).reshape(-1)
    bins = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
    ece = 0.0
    total = max(1, prob_occ.size)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi >= 1.0:
            mask = (prob_occ >= lo) & (prob_occ <= hi)
        else:
            mask = (prob_occ >= lo) & (prob_occ < hi)
        if not np.any(mask):
            continue
        conf = float(prob_occ[mask].mean())
        acc = float(gt_occ[mask].mean())
        ece += (mask.sum() / total) * abs(acc - conf)
    return float(ece)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default="runs/eval_map")
    ap.add_argument("--mc_samples", type=int, default=None)
    ap.add_argument("--difficult_mode", choices=["easy", "all"], default="all")
    args = ap.parse_args()

    cfg = json.load(open(args.config, "r", encoding="utf-8"))

    thr_free = float(cfg.get("eval", {}).get("thr_free", 0.5))
    near_range_m = float(cfg.get("eval", {}).get("near_range_m", 50.0))
    mc_cfg = cfg.get("uncertainty", {})
    mc_samples = int(args.mc_samples if args.mc_samples is not None else mc_cfg.get("mc_samples", 1))

    H = int(cfg.get("radial_geom", {}).get("H", 256))
    r_max = float(cfg.get("radial_geom", {}).get("r_max_m", 103.0))
    near_rows = int(np.floor((near_range_m / max(1e-6, r_max)) * H))
    near_rows = max(1, min(H, near_rows))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = RADIalReady(args.data_root, difficult=(args.difficult_mode == "all"))
    _, _, test_loader = create_loaders(
        ds,
        batch_train=cfg["train"]["batch_size"],
        batch_eval=cfg["test"]["batch_size"],
        num_workers=cfg.get("num_workers", 4),
        split_mode=cfg.get("split_mode", "sequence"),
        seed=cfg.get("seed", 0),
    )

    ckpt = torch.load(args.ckpt, map_location=args.device)
    model, base, dropout_p = build_model_from_ckpt(ckpt, device=args.device)
    model.eval()

    iou_all, f1_all, iou_occ_all = [], [], []
    prec_occ_all, rec_occ_all = [], []
    iou_0_50_overall, iou_0_50_easy, iou_0_50_hard = [], [], []
    prob_occ_all, gt_occ_all, u_occ_all = [], [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Eval"):
            x = batch["radar"].to(args.device).float()
            y_free = batch["free"].to(args.device).float()
            diff_flags = batch["difficult"]
            prob_free, u_free = predict_with_uncertainty(model, x, mc_samples=mc_samples)

            prob_free = prob_free.cpu().numpy()
            u_free = u_free.cpu().numpy()
            gt_free = y_free.cpu().numpy()

            for pf, uf, gf, diff in zip(prob_free, u_free, gt_free, diff_flags):
                pf2 = pf[0]
                uf2 = uf[0]
                gf2 = gf[0].astype(bool)

                m = compute_metrics_free_occ(pf2, gf2, thr=thr_free)
                iou_all.append(m["iou_free"])
                f1_all.append(m["f1_occ"])
                iou_occ_all.append(m["iou_occ"])
                prec_occ_all.append(m["precision_occ"])
                rec_occ_all.append(m["recall_occ"])

                m50 = compute_metrics_free_occ(pf2[:near_rows], gf2[:near_rows], thr=thr_free)
                iou_0_50_overall.append(m50["iou_free"])
                if int(diff) == 0:
                    iou_0_50_easy.append(m50["iou_free"])
                else:
                    iou_0_50_hard.append(m50["iou_free"])

                prob_occ_all.append((1.0 - pf2).reshape(-1))
                gt_occ_all.append((~gf2).reshape(-1))
                u_occ_all.append(uf2.reshape(-1))

    prob_occ = np.concatenate(prob_occ_all, axis=0)
    gt_occ = np.concatenate(gt_occ_all, axis=0)
    u_occ = np.concatenate(u_occ_all, axis=0)

    res = {
        "_meta": {
            "thr_free": float(thr_free),
            "near_range_m": float(near_range_m),
            "near_rows": int(near_rows),
            "mc_samples": int(mc_samples),
            "difficult_mode": args.difficult_mode,
            "model_base": int(base),
            "dropout_p": float(dropout_p),
        },
        "IoU_free_mean": float(np.mean(iou_all)),
        "F1_occ_mean": float(np.mean(f1_all)),
        "IoU_occ_mean": float(np.mean(iou_occ_all)),
        "Occ_precision_mean": float(np.mean(prec_occ_all)),
        "Occ_recall_mean": float(np.mean(rec_occ_all)),
        "IoU_free_0_50m_overall": float(np.mean(iou_0_50_overall)) if iou_0_50_overall else 0.0,
        "IoU_free_0_50m_easy": float(np.mean(iou_0_50_easy)) if iou_0_50_easy else 0.0,
        "IoU_free_0_50m_hard": float(np.mean(iou_0_50_hard)) if iou_0_50_hard else 0.0,
        "ECE_occ_10bins": expected_calibration_error(prob_occ, gt_occ, n_bins=10),
        "Uncertainty_occ_mean": float(np.mean(u_occ)),
        "N_overall": int(len(iou_0_50_overall)),
        "N_easy": int(len(iou_0_50_easy)),
        "N_hard": int(len(iou_0_50_hard)),
    }
    print(json.dumps(res, indent=2))
    json.dump(res, open(out_dir / "metrics.json", "w", encoding="utf-8"), indent=2)

    t, p, r = pr_curve(prob_occ, gt_occ, n_thresh=101)

    plt.figure()
    plt.plot(r, p)
    plt.xlabel("Recall (occupied)")
    plt.ylabel("Precision (occupied)")
    plt.title("PR curve (occupied)")
    plt.grid(True)
    plt.savefig(out_dir / "pr_curve_occ.png", dpi=160, bbox_inches="tight")
    plt.close()
    print("Saved:", out_dir / "pr_curve_occ.png")


if __name__ == "__main__":
    main()
