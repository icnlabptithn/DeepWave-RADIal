import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm

from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady
from radial_edge_nav.src.data.dataloaders import create_loaders
from radial_edge_nav.src.models.unet_small import UNetSmall
from radial_edge_nav.src.utils.losses import CombinedLoss
from radial_edge_nav.src.utils.metrics import compute_metrics_free_occ


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def estimate_pos_weight(train_loader, device, n_batches=50):
    pos = 0.0
    neg = 0.0
    with torch.no_grad():
        for k, batch in enumerate(train_loader):
            if k >= n_batches:
                break
            y = batch["free"].to(device)
            pos += y.sum().item()
            neg += (1.0 - y).sum().item()
    return torch.tensor([neg / (pos + 1e-9)], device=device, dtype=torch.float32)


def resolve_pos_weight(cfg, train_loader, device):
    loss_cfg = cfg.get("loss", {}) if isinstance(cfg, dict) else {}
    pw_cfg = loss_cfg.get("pos_weight", {}) if isinstance(loss_cfg, dict) else {}

    mode = str(pw_cfg.get("mode", "auto")).lower()
    clamp_min = float(pw_cfg.get("clamp_min", 0.1))
    clamp_max = float(pw_cfg.get("clamp_max", 30.0))

    if mode == "fixed":
        v = float(pw_cfg.get("value", 1.0))
    else:
        n_batches = int(pw_cfg.get("n_batches", 50))
        v = float(estimate_pos_weight(train_loader, device, n_batches=n_batches).item())

    v = max(clamp_min, min(clamp_max, v))
    return torch.tensor([v], device=device, dtype=torch.float32)


def compute_near_rows(cfg, fallback_H: int) -> int:
    eval_cfg = cfg.get("eval", {}) if isinstance(cfg, dict) else {}
    near_range_m = float(eval_cfg.get("near_range_m", 50.0))

    rg = cfg.get("radial_geom", {}) if isinstance(cfg, dict) else {}
    H = int(rg.get("H", fallback_H))
    r_max = float(rg.get("r_max_m", 103.0))

    near_rows = int(math.floor((near_range_m / max(1e-6, r_max)) * H))
    near_rows = max(1, min(H, near_rows))
    return near_rows


def build_model(cfg, in_ch: int, device: str):
    model_cfg = cfg.get("model", {})
    base = int(model_cfg.get("base", 32))
    dropout_p = float(model_cfg.get("dropout_p", 0.0))
    model = UNetSmall(in_ch=in_ch, base=base, dropout_p=dropout_p).to(device)
    return model, base, dropout_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--out_dir", default="runs/map_unet")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = json.load(open(args.config, "r", encoding="utf-8"))
    set_seed(cfg.get("seed", 0))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out_dir / "config.json", "w", encoding="utf-8"), indent=2)

    thr_free = float(cfg.get("eval", {}).get("thr_free", 0.5))

    train_cfg = cfg.get("train", {})
    patience = train_cfg.get("early_stopping_patience", cfg.get("early_stopping_patience", None))
    patience = int(patience) if patience is not None else None
    min_delta = float(train_cfg.get("early_stopping_min_delta", 1e-4))
    early_metric = str(train_cfg.get("early_stopping_metric", "iou_free_0_50m")).lower()
    if early_metric not in {"iou_free", "iou_free_0_50m", "f1_occ"}:
        early_metric = "iou_free_0_50m"

    ds = RADIalReady(args.data_root, difficult=False)
    train_loader, val_loader, _ = create_loaders(
        ds,
        batch_train=train_cfg["batch_size"],
        batch_eval=cfg["val"]["batch_size"],
        num_workers=cfg.get("num_workers", 4),
        split_mode=cfg.get("split_mode", "sequence"),
        seed=cfg.get("seed", 0),
    )

    batch0 = next(iter(train_loader))
    in_ch = batch0["radar"].shape[1]
    model, base, dropout_p = build_model(cfg, in_ch=in_ch, device=args.device)

    pos_weight = resolve_pos_weight(cfg, train_loader, args.device)
    criterion = CombinedLoss(cfg.get("loss", {}), pos_weight=pos_weight)

    opt = AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])

    sample_y = batch0["free"]
    H_fallback = int(sample_y.shape[-2])
    near_rows = compute_near_rows(cfg, fallback_H=H_fallback)

    resolved = {
        "thr_free": thr_free,
        "pos_weight": float(pos_weight.item()),
        "near_rows": int(near_rows),
        "model": {"base": base, "dropout_p": dropout_p},
        "early_stopping": {
            "patience": patience,
            "min_delta": min_delta,
            "metric": early_metric,
        },
    }
    with open(out_dir / "resolved_runtime.json", "w", encoding="utf-8") as f:
        json.dump(resolved, f, indent=2)

    log_rows = []
    best_score = -1e9
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        tr_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Train {epoch}"):
            x = batch["radar"].to(args.device).float()
            y = batch["free"].to(args.device).float()

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * x.size(0)
        tr_loss /= max(1, len(train_loader.dataset))

        model.eval()
        iou_list, iou50_list, f1_list = [], [], []
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Val {epoch}"):
                x = batch["radar"].to(args.device).float()
                y = batch["free"].to(args.device).float()
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)

                prob_free = torch.sigmoid(logits).cpu().numpy()
                gt_free = y.cpu().numpy()
                for pf, gf in zip(prob_free, gt_free):
                    pf2 = pf[0]
                    gf2 = gf[0].astype(bool)

                    m_all = compute_metrics_free_occ(pf2, gf2, thr=thr_free)
                    iou_list.append(m_all["iou_free"])
                    f1_list.append(m_all["f1_occ"])

                    m_50 = compute_metrics_free_occ(pf2[:near_rows], gf2[:near_rows], thr=thr_free)
                    iou50_list.append(m_50["iou_free"])

        val_loss /= max(1, len(val_loader.dataset))
        iou = float(np.mean(iou_list)) if iou_list else 0.0
        iou50 = float(np.mean(iou50_list)) if iou50_list else 0.0
        f1 = float(np.mean(f1_list)) if f1_list else 0.0

        if early_metric == "iou_free":
            score = iou
        elif early_metric == "f1_occ":
            score = f1
        else:
            score = iou50

        print(
            f"[Epoch {epoch}] train_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
            f"IoU_free={iou:.4f} IoU_free_0_50m={iou50:.4f} F1_occ={f1:.4f} "
            f"thr_free={thr_free} pos_w={float(pos_weight.item()):.4f} loss={cfg.get('loss', {}).get('type', 'bce')}"
        )

        log_rows.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": val_loss,
            "iou_free": iou,
            "iou_free_0_50m": iou50,
            "f1_occ": f1,
            "thr_free": thr_free,
            "pos_weight": float(pos_weight.item()),
            "near_rows": int(near_rows),
            "score": score,
        })
        with open(out_dir / "training_log.json", "w", encoding="utf-8") as f:
            json.dump(log_rows, f, indent=2)

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "in_ch": in_ch,
            "cfg": cfg,
            "model_meta": {"base": base, "dropout_p": dropout_p},
        }
        torch.save(ckpt, out_dir / "last.pt")

        improved = (score > best_score + min_delta)
        if improved:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save(ckpt, out_dir / "best.pt")
        else:
            bad_epochs += 1

        if patience is not None and bad_epochs >= patience:
            print(f"[EARLY STOP] epoch={epoch} best_epoch={best_epoch} best_score={best_score:.6f}")
            break


if __name__ == "__main__":
    main()
