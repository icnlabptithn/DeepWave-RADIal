#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
import time

import numpy as np
import torch

# ---- make FFTRadNet importable (assumes repo structure: <root>/FFTRadNet) ----
THIS = Path(__file__).resolve()
REPO_ROOT = THIS.parents[2]  # .../radial_edge_nav/fftradnet_bridge/ -> .../<repo root>
FFTRADNET_ROOT = REPO_ROOT / "RADIal" / "FFTRadNet"
sys.path.insert(0, str(FFTRADNET_ROOT))

from model.FFTRadNet import FFTRadNet  # noqa: E402
from dataset.dataset import RADIal  # noqa: E402
from dataset.dataloader import Sequences  # noqa: E402

from radial_edge_nav.src.utils.metrics import compute_metrics_free_occ, pr_curve  # noqa: E402
from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady  # noqa: E402


def seq_split_indices(dataset: RADIal, split: str):
    """Return dataset indices for split in {train,val,test} following official Sequences lists."""
    # Build sample_id -> dataset index mapping
    dict_index_to_keys = {int(s): i for i, s in enumerate(dataset.sample_keys)}

    # Validation/Test sample_ids are collected from labels[:,14] (sequence name), then mapped to dataset indices.
    val_ids = []
    test_ids = []

    if split in ("val", "test"):
        for seq in Sequences["Validation"]:
            idx = np.where(dataset.labels[:, 14] == seq)[0]
            if len(idx) > 0:
                val_ids.append(dataset.labels[idx, 0])
        for seq in Sequences["Test"]:
            idx = np.where(dataset.labels[:, 14] == seq)[0]
            if len(idx) > 0:
                test_ids.append(dataset.labels[idx, 0])

        if val_ids:
            val_sample_ids = np.unique(np.concatenate(val_ids)).astype(int).tolist()
        else:
            val_sample_ids = []
        if test_ids:
            test_sample_ids = np.unique(np.concatenate(test_ids)).astype(int).tolist()
        else:
            test_sample_ids = []

        val_idx = [dict_index_to_keys[sid] for sid in val_sample_ids if sid in dict_index_to_keys]
        test_idx = [dict_index_to_keys[sid] for sid in test_sample_ids if sid in dict_index_to_keys]

        if split == "val":
            return val_idx
        return test_idx

    # Train = all - (val ∪ test)
    val_idx = seq_split_indices(dataset, "val")
    test_idx = seq_split_indices(dataset, "test")
    all_idx = np.arange(len(dataset))
    train_idx = np.setdiff1d(all_idx, np.unique(np.concatenate([val_idx, test_idx])))
    return train_idx.tolist()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, type=str, help="RADIal ready-to-use root containing labels.csv, radar_FFT/, radar_Freespace/, camera/")
    ap.add_argument("--checkpoint", required=True, type=str, help="Path to official FFTRadNet .pth checkpoint (downloaded from the Google Drive folder in FFTRadNet README)")
    ap.add_argument("--config", default=str(FFTRADNET_ROOT / "config" / "config_FFTRadNet_192_56.json"), type=str, help="FFTRadNet config json")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"], help="Which split to run export/eval on")
    ap.add_argument("--out_dir", default="runs/fftradnet_export", type=str)
    ap.add_argument("--thr", default=0.5, type=float, help="Threshold on p_free for binary metrics")
    ap.add_argument("--limit", default=0, type=int, help="Optional cap on number of samples (0=all)")
    ap.add_argument("--device", default="cuda:0", type=str)
    ap.add_argument("--difficult", action="store_true", default=True, help=argparse.SUPPRESS)  # always include all samples
    ap.add_argument("--easy_only", action="store_true", default=False, help="Restrict to easy samples only (labels[:,-1]==0), matching the paper's Easy column")
    ap.add_argument("--save_debug", action="store_true", help="Save debug npy/png for a few samples")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    pfree_dir = out_dir / "p_free"
    dbg_dir = out_dir / "debug"
    pfree_dir.mkdir(parents=True, exist_ok=True)
    if args.save_debug:
        dbg_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.load(open(args.config, "r", encoding="utf-8"))
    cfg["dataset"]["root_dir"] = str(Path(args.data_root).resolve())

    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")

    # Dataset (official loader)
    dataset = RADIal(
        root_dir=cfg["dataset"]["root_dir"],
        statistics=cfg["dataset"]["statistics"],
        encoder=None,
        difficult=args.difficult,
    )

    # Build sample_id -> difficult mapping (RADIalReady handles per-sample dedup)
    ready_ds = RADIalReady(args.data_root, difficult=True)
    sid_to_difficult = {int(ready_ds[i]["sample_id"]): int(ready_ds[i]["difficult"])
                        for i in range(len(ready_ds))}

    if args.split == "all":
        indices = list(range(len(dataset)))
    else:
        indices = seq_split_indices(dataset, args.split)

    if args.easy_only:
        indices = [i for i in indices if dataset.labels[i, -1] == 0]

    if args.limit and args.limit > 0:
        indices = indices[: args.limit]

    # Model
    net = FFTRadNet(
        blocks=cfg["model"]["backbone_block"],
        mimo_layer=cfg["model"]["MIMO_output"],
        channels=cfg["model"]["channels"],
        regression_layer=2,
        detection_head=cfg["model"]["DetectionHead"],
        segmentation_head=cfg["model"]["SegmentationHead"],
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only= False)
    raw_sd = ckpt["net_state_dict"]
    # Remap checkpoint keys saved under old naming convention:
    #   backbone.preproc.* -> FPN.pre_enc.*
    #   backbone.*         -> FPN.*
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

    # Metrics accumulation
    iou_free_list = []
    iou_free_0_50m_list = []
    iou_occ_0_50m_list = []
    f1_occ_list = []
    p_list, r_list = [], []
    difficult_flags = []  # per-sample: 0=easy, 1=hard

    # PR curve for occupied
    pr_accum = None
    pr_count = 0

    # simple latency measure (per sample, model only)
    times_ms = []

    for j, di in enumerate(indices):
        radar_fft, gt_free, _, _, _ = dataset[di]
        sample_id = int(dataset.sample_keys[di])

        x = torch.from_numpy(radar_fft).permute(2, 0, 1).unsqueeze(0).float().to(device)

        t0 = time.perf_counter()
        out = net(x)
        torch.cuda.synchronize() if device.type == "cuda" else None
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

        p_free = torch.sigmoid(out["Segmentation"])[0, 0].detach().cpu().numpy().astype(np.float32)

        np.save(pfree_dir / f"p_free_{sample_id:06d}.npy", p_free)

        difficult_flags.append(sid_to_difficult.get(sample_id, 0))

        m = compute_metrics_free_occ(p_free, gt_free, thr=args.thr)
        iou_free_list.append(m["iou_free"])
        f1_occ_list.append(m["f1_occ"])

        # 0..124 rows == 0..50m in official evaluation
        p_free_0_50 = p_free[:124]
        gt_free_0_50 = gt_free[:124]
        m_0_50 = compute_metrics_free_occ(p_free_0_50, gt_free_0_50, thr=args.thr)
        iou_free_0_50m_list.append(m_0_50["iou_free"])
        iou_occ_0_50m_list.append(m_0_50["iou_occ"])

        # Occupied PR at many thresholds (accumulate)
        p_occ = 1.0 - p_free
        gt_occ = np.logical_not(gt_free)
        thr_arr, prec_arr, rec_arr = pr_curve(p_occ.reshape(-1), gt_occ.reshape(-1), n_thresh=101)
        pr = {"thresholds": thr_arr, "precision": prec_arr, "recall": rec_arr}
        if pr_accum is None:
            pr_accum = {k: pr[k].copy() for k in pr}
        else:
            for k in pr_accum:
                pr_accum[k] += pr[k]
        pr_count += 1

        # precision/recall at the chosen threshold
        pred_occ = p_occ >= (1.0 - args.thr)
        tp = np.logical_and(pred_occ, gt_occ).sum()
        fp = np.logical_and(pred_occ, np.logical_not(gt_occ)).sum()
        fn = np.logical_and(np.logical_not(pred_occ), gt_occ).sum()
        prec = float(tp / (tp + fp + 1e-9))
        rec = float(tp / (tp + fn + 1e-9))
        p_list.append(prec)
        r_list.append(rec)

        if args.save_debug and j < 8:
            # Save a small debug package
            np.save(dbg_dir / f"gt_free_{sample_id:06d}.npy", gt_free.astype(np.uint8))
            np.save(dbg_dir / f"p_free_{sample_id:06d}.npy", p_free)

    # finalize PR curve (mean across samples)
    if pr_accum is not None and pr_count > 0:
        pr_mean = {k: (pr_accum[k] / pr_count).tolist() for k in pr_accum}
    else:
        pr_mean = None

    diff_arr = np.array(difficult_flags)
    iou_arr = np.array(iou_free_0_50m_list)
    easy_mask = diff_arr == 0
    hard_mask = diff_arr == 1

    summary = {
        "split": args.split,
        "N": len(indices),
        "N_easy": int(easy_mask.sum()),
        "N_hard": int(hard_mask.sum()),
        "thr_p_free": args.thr,
        "iou_free_mean": float(np.mean(iou_free_list)) if iou_free_list else 0.0,
        "IoU_free_0_50m_overall": float(iou_arr.mean()) if len(iou_arr) else 0.0,
        "IoU_free_0_50m_easy": float(iou_arr[easy_mask].mean()) if easy_mask.any() else 0.0,
        "IoU_free_0_50m_hard": float(iou_arr[hard_mask].mean()) if hard_mask.any() else 0.0,
        "iou_occ_0_50m_mean": float(np.mean(iou_occ_0_50m_list)) if iou_occ_0_50m_list else 0.0,
        "f1_occ_mean": float(np.mean(f1_occ_list)) if f1_occ_list else 0.0,
        "occ_precision_mean": float(np.mean(p_list)) if p_list else 0.0,
        "occ_recall_mean": float(np.mean(r_list)) if r_list else 0.0,
        "model_latency_ms_mean": float(np.mean(times_ms)) if times_ms else 0.0,
        "model_latency_ms_p95": float(np.percentile(times_ms, 95)) if len(times_ms) >= 20 else (float(np.max(times_ms)) if times_ms else 0.0),
        "pr_curve_occ_mean": pr_mean,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out_dir / "mapping_metrics.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "pr_curve_occ_mean"}, indent=2))
    print("Saved:")
    print(" -", out_dir / "mapping_metrics.json")
    print(" -", pfree_dir)


if __name__ == "__main__":
    main()
