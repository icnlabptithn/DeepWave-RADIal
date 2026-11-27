import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import Resize, CenterCrop
import torchvision.transforms as T


@dataclass(frozen=True)
class RADIalReadyLayout:
    """Expected 'ready-to-use' layout (as used by official FFTRadNet loader)."""
    labels_csv: str = "labels.csv"
    radar_fft_dir: str = "radar_FFT"
    radar_freespace_dir: str = "radar_Freespace"
    camera_dir: str = "camera"


class RADIalReady(Dataset):
    """
    Minimal dataset for occupancy/free-space mapping (ready-to-use data).
    - input: radar_FFT (real+imag concatenated), shape (H,W,C)
    - label: freespace segmap boolean, shape (256,224)

    Matches official behavior:
    - segmap PNG is [512,900], then CenterCrop((512,448)), then Resize((256,224))
    - freespace pixels are 255
    """

    def __init__(
        self,
        root_dir: str,
        difficult: bool = True,
        statistics: Optional[dict] = None,
        layout: RADIalReadyLayout = RADIalReadyLayout(),
        load_camera: bool = False,
    ):
        self.root_dir = root_dir
        self.layout = layout
        self.statistics = statistics
        self.load_camera = bool(load_camera)

        labels_path = os.path.join(root_dir, layout.labels_csv)
        if not os.path.exists(labels_path):
            raise FileNotFoundError(f"labels.csv not found: {labels_path}")

        self.labels = pd.read_csv(labels_path).to_numpy()

        # Official behavior: keep only easy samples if difficult==False (last col == 0)
        if not difficult:
            ids = np.where(self.labels[:, -1] == 0)[0]
            self.labels = self.labels[np.unique(ids)]

        # Group entries by sample_id
        self.unique_ids = np.unique(self.labels[:, 0])
        self.label_dict = {}
        for sid in self.unique_ids:
            self.label_dict[int(sid)] = np.where(self.labels[:, 0] == sid)[0]
        self.sample_ids = list(self.label_dict.keys())

        self.resize = Resize((256, 224), interpolation=T.InterpolationMode.NEAREST)
        self.crop = CenterCrop((512, 448))

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _read_radar_fft(self, sample_id: int) -> np.ndarray:
        p = os.path.join(self.root_dir, self.layout.radar_fft_dir, f"fft_{sample_id:06d}.npy")
        if not os.path.exists(p):
            raise FileNotFoundError(f"radar FFT file missing: {p}")
        x = np.load(p, allow_pickle=False)  # complex array; never execute pickled data
        if x.ndim != 3:
            raise ValueError(f"Expected radar FFT as HWC complex array; {p} has shape {x.shape}")
        radar_fft = np.concatenate([x.real, x.imag], axis=2).astype(np.float32)
        if not np.isfinite(radar_fft).all():
            raise ValueError(f"Nonfinite FFT values in {p}")

        if self.statistics is not None:
            mu = self.statistics.get("input_mean", None)
            sig = self.statistics.get("input_std", None)
            if mu is not None and sig is not None:
                for i in range(len(mu)):
                    radar_fft[..., i] = (radar_fft[..., i] - mu[i]) / (sig[i] + 1e-8)
        return radar_fft

    def _read_freespace(self, sample_id: int) -> np.ndarray:
        p = os.path.join(self.root_dir, self.layout.radar_freespace_dir, f"freespace_{sample_id:06d}.png")
        if not os.path.exists(p):
            raise FileNotFoundError(f"freespace PNG missing: {p}")
        seg = Image.open(p)
        seg = self.crop(seg)
        seg = np.asarray(self.resize(seg))
        free = (seg == 255)
        return free

    def _read_camera(self, sample_id: int):
        p = os.path.join(self.root_dir, self.layout.camera_dir, f"image_{sample_id:06d}.jpg")
        if not os.path.exists(p):
            return None
        return np.asarray(Image.open(p))

    def __getitem__(self, idx: int):
        sample_id = int(self.sample_ids[idx])
        radar_fft = self._read_radar_fft(sample_id)
        free = self._read_freespace(sample_id)
        img = self._read_camera(sample_id) if self.load_camera else None

        # Official split uses labels[:,14] as sequence name.
        seq_name = None
        difficult_flag = 0
        try:
            row_idx = self.label_dict[sample_id][0]
            seq_name = self.labels[row_idx, 14]
            difficult_flag = int(self.labels[row_idx, -1])
        except Exception:
            pass

        return {"sample_id": sample_id, "radar_fft": radar_fft, "free": free, "seq": seq_name, "image": img, "difficult": difficult_flag}


def radial_collate(batch):
    radar = [torch.from_numpy(b["radar_fft"]).permute(2, 0, 1) for b in batch]
    free = [torch.from_numpy(b["free"].astype(np.float32)).unsqueeze(0) for b in batch]
    sample_id = [b["sample_id"] for b in batch]
    seq = [b["seq"] for b in batch]
    difficult = [b["difficult"] for b in batch]
    return {"sample_id": sample_id, "seq": seq, "radar": torch.stack(radar, dim=0), "free": torch.stack(free, dim=0), "difficult": difficult}
