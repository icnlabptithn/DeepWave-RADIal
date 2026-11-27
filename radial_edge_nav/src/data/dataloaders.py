from __future__ import annotations

import numpy as np
from torch.utils.data import DataLoader, Subset

from .radial_ready_dataset import radial_collate
from .splits import SEQUENCES


def make_sequence_split(dataset):
    """Fixed sequence split for strict comparability (as in official code)."""
    idx_to_seq = []
    for i in range(len(dataset)):
        item = dataset[i]
        idx_to_seq.append(item.get("seq", None))

    val_ids, test_ids = [], []
    for i, seq in enumerate(idx_to_seq):
        if seq in SEQUENCES["Validation"]:
            val_ids.append(i)
        elif seq in SEQUENCES["Test"]:
            test_ids.append(i)

    train_ids = np.setdiff1d(np.arange(len(dataset)), np.array(val_ids + test_ids, dtype=np.int64))
    return train_ids.tolist(), val_ids, test_ids


def create_loaders(dataset, batch_train=8, batch_eval=8, num_workers=4, split_mode="sequence", seed=0):
    if split_mode != "sequence":
        raise ValueError("This template supports only split_mode='sequence' (for comparability).")

    train_ids, val_ids, test_ids = make_sequence_split(dataset)
    train_ds = Subset(dataset, train_ids)
    val_ds = Subset(dataset, val_ids)
    test_ds = Subset(dataset, test_ids)

    train_loader = DataLoader(train_ds, batch_size=batch_train, shuffle=True, num_workers=num_workers,
                              pin_memory=True, collate_fn=radial_collate)
    val_loader = DataLoader(val_ds, batch_size=batch_eval, shuffle=False, num_workers=num_workers,
                            pin_memory=True, collate_fn=radial_collate)
    test_loader = DataLoader(test_ds, batch_size=batch_eval, shuffle=False, num_workers=num_workers,
                             pin_memory=True, collate_fn=radial_collate)
    return train_loader, val_loader, test_loader
