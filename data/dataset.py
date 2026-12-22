"""
Unified ETTh1 Data Pipeline (Strict 6:2:2 Pre-Split, Zero Data Leakage).

Supports BOTH:
  - Phase-1 pure mode (return_aux=False): yields (x [B,96,7], y [B,O,7])
  - Phase-2 feature-enriched mode (return_aux=True): yields (x, y, aux_dict)
    where aux_dict carries deterministic calendar features (hod_idx, how_idx,
    x_cal, y_cal) and strictly causal, train-standardized physics features (x_phys).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .features import build_feature_matrix

FEATURE_COLS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
TARGET_COL = "OT"
TARGET_IDX = FEATURE_COLS.index(TARGET_COL)


class StandardScalerNP:
    """NumPy Z-score scaler fitted strictly on training split."""

    def __init__(self):
        self.mean: np.ndarray = None
        self.std: np.ndarray = None

    def fit(self, data: np.ndarray) -> "StandardScalerNP":
        if data.shape[1] == 0:
            self.mean = np.zeros((0,), dtype=np.float32)
            self.std = np.ones((0,), dtype=np.float32)
            return self
        self.mean = data.mean(axis=0, keepdims=False).astype(np.float32)
        self.std = data.std(axis=0, keepdims=False).astype(np.float32)
        self.std = np.where(self.std < 1e-8, 1.0, self.std).astype(np.float32)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        if data.shape[1] == 0:
            return data.astype(np.float32)
        return ((data - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        if data.shape[1] == 0:
            return data.astype(np.float32)
        return (data * self.std + self.mean).astype(np.float32)


class ETTDataset(Dataset):
    """Sliding-window multivariate time-series dataset for ETTh1."""

    def __init__(
        self,
        data: np.ndarray,
        dates: np.ndarray,
        seq_len: int = 96,
        pred_len: int = 96,
        return_aux: bool = False,
        hod_idx: Optional[np.ndarray] = None,
        how_idx: Optional[np.ndarray] = None,
        cal_mat: Optional[np.ndarray] = None,
        phys_mat: Optional[np.ndarray] = None,
    ):
        assert data.ndim == 2 and data.shape[1] == len(FEATURE_COLS)
        self.data = torch.from_numpy(data.astype(np.float32))
        self.dates = dates
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.return_aux = return_aux
        self.num_windows = len(data) - seq_len - pred_len + 1
        assert self.num_windows > 0

        if self.return_aux:
            self.hod_idx = torch.from_numpy(hod_idx.astype(np.int64))
            self.how_idx = torch.from_numpy(how_idx.astype(np.int64))
            self.cal_mat = torch.from_numpy(cal_mat.astype(np.float32))
            self.phys_mat = torch.from_numpy(phys_mat.astype(np.float32))

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, idx: int):
        s0 = idx
        s1 = idx + self.seq_len
        s2 = s1 + self.pred_len
        x = self.data[s0:s1]
        y = self.data[s1:s2]
        if not self.return_aux:
            return x, y
        aux = {
            "hod_in": self.hod_idx[s0:s1],
            "hod_out": self.hod_idx[s1:s2],
            "how_in": self.how_idx[s0:s1],
            "how_out": self.how_idx[s1:s2],
            "x_cal": self.cal_mat[s0:s1],
            "y_cal": self.cal_mat[s1:s2],
            "x_phys": self.phys_mat[s0:s1],
        }
        return x, y, aux


def create_dataloaders(
    data_dir: str,
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    return_aux: bool = False,
    cal_groups: Optional[List[str]] = None,
    phys_groups: Optional[List[str]] = None,
) -> Dict:
    """Create train/val/test DataLoaders and train-fitted StandardScalers."""
    data_path = Path(data_dir)
    tr_df = pd.read_csv(data_path / "train_set.csv")
    va_df = pd.read_csv(data_path / "validation_set.csv")
    te_df = pd.read_csv(data_path / "test_set.csv")

    tr_raw = tr_df[FEATURE_COLS].values.astype(np.float32)
    va_raw = va_df[FEATURE_COLS].values.astype(np.float32)
    te_raw = te_df[FEATURE_COLS].values.astype(np.float32)

    scaler = StandardScalerNP().fit(tr_raw)
    tr_scaled = scaler.transform(tr_raw)
    va_scaled = scaler.transform(va_raw)
    te_scaled = scaler.transform(te_raw)

    aux_tr = aux_va = aux_te = {}
    d_cal = 0
    d_phys = 0
    if return_aux:
        if cal_groups is None:
            cal_groups = ["cal_hod", "cal_dow"]
        if phys_groups is None:
            phys_groups = ["apparent_power", "load_diff", "thermal_ema"]

        hod_tr, how_tr, cal_tr, phys_tr = build_feature_matrix(tr_df, cal_groups, phys_groups)
        hod_va, how_va, cal_va, phys_va = build_feature_matrix(va_df, cal_groups, phys_groups)
        hod_te, how_te, cal_te, phys_te = build_feature_matrix(te_df, cal_groups, phys_groups)

        phys_scaler = StandardScalerNP().fit(phys_tr)
        phys_tr = phys_scaler.transform(phys_tr)
        phys_va = phys_scaler.transform(phys_va)
        phys_te = phys_scaler.transform(phys_te)

        d_cal = cal_tr.shape[1]
        d_phys = phys_tr.shape[1]

        aux_tr = dict(hod_idx=hod_tr, how_idx=how_tr, cal_mat=cal_tr, phys_mat=phys_tr)
        aux_va = dict(hod_idx=hod_va, how_idx=how_va, cal_mat=cal_va, phys_mat=phys_va)
        aux_te = dict(hod_idx=hod_te, how_idx=how_te, cal_mat=cal_te, phys_mat=phys_te)

    train_ds = ETTDataset(tr_scaled, tr_df["date"].values, seq_len, pred_len, return_aux=return_aux, **aux_tr)
    val_ds = ETTDataset(va_scaled, va_df["date"].values, seq_len, pred_len, return_aux=return_aux, **aux_va)
    test_ds = ETTDataset(te_scaled, te_df["date"].values, seq_len, pred_len, return_aux=return_aux, **aux_te)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        generator=g,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "scaler": scaler,
        "meta": {
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "n_test": len(test_ds),
            "seq_len": seq_len,
            "pred_len": pred_len,
            "num_features": len(FEATURE_COLS),
            "d_cal": d_cal,
            "d_phys": d_phys,
            "ot_mean": float(scaler.mean[TARGET_IDX]),
            "ot_std": float(scaler.std[TARGET_IDX]),
        },
    }
