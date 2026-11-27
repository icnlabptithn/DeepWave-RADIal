import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady
from radial_edge_nav.src.data.dataloaders import create_loaders
from radial_edge_nav.src.models.unet_small import UNetSmall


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
    return model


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


def reliability(prob, gt, n_bins=10):
    prob = prob.reshape(-1).astype(np.float32)
    gt = gt.reshape(-1).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
    rows = []
    ece = 0.0
    total = max(1, prob.size)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi >= 1.0:
            mask = (prob >= lo) & (prob <= hi)
        else:
            mask = (prob >= lo) & (prob < hi)
        count = int(mask.sum())
        if count == 0:
            rows.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": 0, "confidence": 0.0, "accuracy": 0.0})
            continue
        conf = float(prob[mask].mean())
        acc = float(gt[mask].mean())
        ece += (count / total) * abs(acc - conf)
        rows.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": count, "confidence": conf, "accuracy": acc})
    return float(ece), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default="runs/eval_calibration")
    ap.add_argument("--mc_samples", type=int, default=None)
    ap.add_argument("--difficult_mode", choices=["easy", "all"], default="all")
    args = ap.parse_args()

    cfg = json.load(open(args.config, "r", encoding="utf-8"))
    mc_samples = int(args.mc_samples if args.mc_samples is not None else cfg.get("uncertainty", {}).get("mc_samples", 1))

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
    model = build_model_from_ckpt(ckpt, args.device)
    model.eval()

    prob_occ_all, gt_occ_all = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Calib"):
            x = batch["radar"].to(args.device).float()
            y_free = batch["free"].to(args.device).float()
            p_free, _ = predict_with_uncertainty(model, x, mc_samples=mc_samples)
            p_occ = (1.0 - p_free).cpu().numpy()
            gt_occ = (1.0 - y_free).cpu().numpy()
            prob_occ_all.append(p_occ.reshape(-1))
            gt_occ_all.append(gt_occ.reshape(-1))

    prob_occ = np.concatenate(prob_occ_all, axis=0)
    gt_occ = np.concatenate(gt_occ_all, axis=0)
    ece, rows = reliability(prob_occ, gt_occ, n_bins=10)

    out = {
        "ece_occ_10bins": ece,
        "mc_samples": int(mc_samples),
        "difficult_mode": args.difficult_mode,
        "bins": rows,
    }
    print(json.dumps(out, indent=2))
    json.dump(out, open(out_dir / "calibration.json", "w", encoding="utf-8"), indent=2)
    print("Saved:", out_dir / "calibration.json")


if __name__ == "__main__":
    main()
