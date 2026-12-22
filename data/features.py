"""
Leak-Free Calendar & Electrical/Thermal Physics Feature Engineering for ETTh1.

Feature Groups:
  A. Calendar Cyclic Features (deterministic from `date` column):
     - hod_idx: integer Hour-of-Day in [0, 23]
     - how_idx: integer Hour-of-Week in [0, 167]
     - cal_hod (4 dims): sin/cos(2*pi*h/24), sin/cos(4*pi*h/24)
     - cal_dow (3 dims): sin/cos(2*pi*dow/7), is_weekend
     - cal_month (2 dims, NEGATIVE CONTROL): sin/cos(2*pi*month/12)
  B. Electrical & Thermal Physics Features (strictly causal from raw load columns):
     - apparent_power (3 dims): S_H, S_M, S_L = sqrt(UFL^2 + ULL^2)
     - load_diff (2 dims): HUFL - MUFL, HULL - MULL
     - thermal_ema (2 dims): causal EMA(tau=6h, 24h) of (S_H^2 + S_M^2) ~ Joule heating
  C. Causal Temporal Dynamics (3 dims):
     - diff24_OT, diff24_HUFL, roll24_std_HUFL
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

FEATURE_GROUPS = {
    "cal_hod": ["hod_sin1", "hod_cos1", "hod_sin2", "hod_cos2"],
    "cal_dow": ["dow_sin", "dow_cos", "is_weekend"],
    "cal_month": ["mon_sin", "mon_cos"],
    "apparent_power": ["S_H", "S_M", "S_L"],
    "load_diff": ["diff_HU_MU", "diff_HL_ML"],
    "thermal_ema": ["ema6_heat", "ema24_heat"],
    "causal_dyn": ["diff24_OT", "diff24_HUFL", "std24_HUFL"],
}


def extract_calendar_features(dates: pd.Series) -> Dict[str, np.ndarray]:
    """Extract strictly deterministic calendar indices and cyclic encodings from `date`."""
    dt = pd.to_datetime(dates)
    hod = dt.dt.hour.values.astype(np.int64)
    dow = dt.dt.dayofweek.values.astype(np.int64)
    how = (dow * 24 + hod).astype(np.int64)
    mon = (dt.dt.month.values - 1).astype(np.float32)

    hod_f = hod.astype(np.float32)
    dow_f = dow.astype(np.float32)

    cal_hod = np.stack(
        [
            np.sin(2.0 * np.pi * hod_f / 24.0),
            np.cos(2.0 * np.pi * hod_f / 24.0),
            np.sin(4.0 * np.pi * hod_f / 24.0),
            np.cos(4.0 * np.pi * hod_f / 24.0),
        ],
        axis=-1,
    ).astype(np.float32)

    cal_dow = np.stack(
        [
            np.sin(2.0 * np.pi * dow_f / 7.0),
            np.cos(2.0 * np.pi * dow_f / 7.0),
            (dow >= 5).astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)

    cal_month = np.stack(
        [
            np.sin(2.0 * np.pi * mon / 12.0),
            np.cos(2.0 * np.pi * mon / 12.0),
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "hod_idx": hod,
        "how_idx": how,
        "cal_hod": cal_hod,
        "cal_dow": cal_dow,
        "cal_month": cal_month,
    }


def extract_physics_features(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Compute strictly causal electrical/thermal physics and local dynamic features."""
    hufl = df["HUFL"].values.astype(np.float64)
    hull = df["HULL"].values.astype(np.float64)
    mufl = df["MUFL"].values.astype(np.float64)
    mull = df["MULL"].values.astype(np.float64)
    lufl = df["LUFL"].values.astype(np.float64)
    lull = df["LULL"].values.astype(np.float64)
    ot = df["OT"].values.astype(np.float64)

    # 1. Apparent power S = sqrt(P^2 + Q^2)
    s_h = np.sqrt(hufl ** 2 + hull ** 2)
    s_m = np.sqrt(mufl ** 2 + mull ** 2)
    s_l = np.sqrt(lufl ** 2 + lull ** 2)
    apparent_power = np.stack([s_h, s_m, s_l], axis=-1).astype(np.float32)

    # 2. Collinear load differentials (isolates high-voltage delta)
    load_diff = np.stack([hufl - mufl, hull - mull], axis=-1).astype(np.float32)

    # 3. Causal first-order thermal inertia EMA of Joule heating proxy (S_H^2 + S_M^2)
    heat_proxy = pd.Series(s_h ** 2 + s_m ** 2)
    ema6 = heat_proxy.ewm(span=6, adjust=False).mean().values
    ema24 = heat_proxy.ewm(span=24, adjust=False).mean().values
    thermal_ema = np.stack([ema6, ema24], axis=-1).astype(np.float32)

    # 4. Strictly causal 24h seasonal difference & rolling 24h volatility
    diff24_ot = pd.Series(ot).diff(24).fillna(0.0).values
    diff24_hufl = pd.Series(hufl).diff(24).fillna(0.0).values
    std24_hufl = pd.Series(hufl).rolling(24, min_periods=1).std().fillna(0.0).values
    causal_dyn = np.stack([diff24_ot, diff24_hufl, std24_hufl], axis=-1).astype(np.float32)

    return {
        "apparent_power": apparent_power,
        "load_diff": load_diff,
        "thermal_ema": thermal_ema,
        "causal_dyn": causal_dyn,
    }


def build_feature_matrix(
    df: pd.DataFrame,
    cal_groups: List[str],
    phys_groups: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      hod_idx : [T] int64
      how_idx : [T] int64
      cal_mat : [T, D_cal] float32 (already bounded in [-1, 1], no scaling needed)
      phys_mat: [T, D_phys] float32 (raw scale, to be Z-scored strictly on train split)
    """
    cal_dict = extract_calendar_features(df["date"])
    phys_dict = extract_physics_features(df)

    if cal_groups:
        cal_mat = np.concatenate([cal_dict[g] for g in cal_groups], axis=-1).astype(np.float32)
    else:
        cal_mat = np.zeros((len(df), 0), dtype=np.float32)

    if phys_groups:
        phys_mat = np.concatenate([phys_dict[g] for g in phys_groups], axis=-1).astype(np.float32)
    else:
        phys_mat = np.zeros((len(df), 0), dtype=np.float32)

    return cal_dict["hod_idx"], cal_dict["how_idx"], cal_mat, phys_mat
