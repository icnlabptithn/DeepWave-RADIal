import argparse
import json

import numpy as np

from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady
from radial_edge_nav.src.data.dataloaders import create_loaders


def compute_free_ratio(loader):
    ratios = []
    for batch in loader:
        free = batch["free"].numpy()  # (B, 1, H, W)
        for sample in free:
            ratios.append(float(sample.mean()))
    return np.array(ratios)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--config", default="configs/default.json")
    args = ap.parse_args()

    cfg = json.load(open(args.config, "r", encoding="utf-8"))

    ds = RADIalReady(args.data_root, difficult=True)
    train_loader, val_loader, test_loader = create_loaders(
        ds,
        batch_train=cfg["train"]["batch_size"],
        batch_eval=cfg["test"]["batch_size"],
        num_workers=0,
        split_mode=cfg.get("split_mode", "sequence"),
        seed=cfg.get("seed", 0),
    )

    splits = [("Train", train_loader), ("Val  ", val_loader), ("Test ", test_loader)]
    for name, loader in splits:
        r = compute_free_ratio(loader)
        print(f"[{name}] N={len(r):4d}  free_ratio: {r.mean():.4f} ± {r.std():.4f}  (min={r.min():.4f} max={r.max():.4f})")


if __name__ == "__main__":
    main()
