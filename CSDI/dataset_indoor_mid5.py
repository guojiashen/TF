# -*- coding: utf-8 -*-
"""
dataset_indoor_mid5.py

Adapter dataset for running the official CSDI implementation on the Indoor mid5
trajectory imputation task.

Task alignment with FlowField_TrajImpute:
  - seq_len = 25
  - pred_start = 10
  - pred_end = 14
  - input files are only masked trajectory pickle files
  - features are continuous coordinates [x, y]
  - no map/grid/grid_id/adjacency input is used

Returned batch keys follow the official CSDI convention:
  observed_data: [T, K] = full scaled xy, K=2
  observed_mask: [T, K] = 1 where full xy exists
  gt_mask:       [T, K] = 1 for conditional observed points, 0 for target mid5 points
  timepoints:    [T]
"""

import os
import pickle
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def load_pkl(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def unwrap(obj: Any) -> Sequence[Any]:
    if isinstance(obj, dict):
        for key in ["data", "trajectories", "traj", "items", "samples"]:
            if key in obj and isinstance(obj[key], (list, tuple)):
                return obj[key]
    if isinstance(obj, (list, tuple)):
        return obj
    raise ValueError("pkl should be a list or a dict containing data/trajectories/items/samples")


def arr(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def get_first(item: Dict[str, Any], keys: Sequence[str]) -> np.ndarray:
    for k in keys:
        if k in item:
            return arr(item[k])
    raise KeyError(f"Cannot find any of keys: {keys}")


class IndoorMid5Dataset(Dataset):
    """Indoor mid5 fixed-gap trajectory imputation dataset for CSDI."""

    def __init__(
        self,
        pkl_path: str,
        seq_len: int = 25,
        pred_start: int = 10,
        pred_end: int = 14,
        use_relative_time: bool = False,
    ):
        super().__init__()
        self.pkl_path = pkl_path
        self.seq_len = int(seq_len)
        self.pred_start = int(pred_start)
        self.pred_end = int(pred_end)
        self.use_relative_time = bool(use_relative_time)
        if not os.path.isfile(pkl_path):
            raise FileNotFoundError(pkl_path)

        raw = unwrap(load_pkl(pkl_path))
        self.samples: List[Dict[str, np.ndarray]] = []

        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                # Full normalized/scaled coordinates are used as the reconstruction target.
                x_full = get_first(item, ["scaled_x_raw", "scaled_x", "x_raw", "x"])
                y_full = get_first(item, ["scaled_y_raw", "scaled_y", "y_raw", "y"])
            except Exception:
                continue

            if len(x_full) != self.seq_len or len(y_full) != self.seq_len:
                continue

            data = np.stack([x_full, y_full], axis=-1).astype(np.float32)  # [T, 2]
            observed_mask = np.isfinite(data).astype(np.float32)
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

            # CSDI convention: gt_mask=1 means conditioning/observed; target is observed_mask - gt_mask.
            gt_mask = observed_mask.copy()
            gt_mask[self.pred_start : self.pred_end + 1, :] = 0.0

            if self.use_relative_time:
                try:
                    tp = get_first(
                        item,
                        [
                            "scaled_rt_masked",
                            "scaled_relative_time_masked",
                            "relative_time_masked",
                            "rt_masked",
                            "scaled_relative_time",
                            "relative_time",
                            "rt",
                        ],
                    )
                    if len(tp) != self.seq_len:
                        tp = np.arange(self.seq_len, dtype=np.float32)
                except Exception:
                    tp = np.arange(self.seq_len, dtype=np.float32)
            else:
                tp = np.arange(self.seq_len, dtype=np.float32)

            self.samples.append(
                {
                    "observed_data": data,
                    "observed_mask": observed_mask,
                    "gt_mask": gt_mask.astype(np.float32),
                    "timepoints": tp.astype(np.float32),
                }
            )

        if not self.samples:
            raise RuntimeError(f"No valid samples were loaded from {pkl_path}")

        print(
            f"✅ IndoorMid5Dataset: {pkl_path} -> {len(self.samples)} samples, "
            f"seq_len={self.seq_len}, missing=[{self.pred_start},{self.pred_end}]"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        s = self.samples[index]
        return {k: torch.tensor(v, dtype=torch.float32) for k, v in s.items()}


def get_dataloaders(
    train_pkl: str,
    val_pkl: str,
    test_pkl: str,
    batch_size: int = 64,
    seq_len: int = 25,
    pred_start: int = 10,
    pred_end: int = 14,
    num_workers: int = 0,
    use_relative_time: bool = False,
):
    train_ds = IndoorMid5Dataset(train_pkl, seq_len, pred_start, pred_end, use_relative_time)
    val_ds = IndoorMid5Dataset(val_pkl, seq_len, pred_start, pred_end, use_relative_time)
    test_ds = IndoorMid5Dataset(test_pkl, seq_len, pred_start, pred_end, use_relative_time)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
