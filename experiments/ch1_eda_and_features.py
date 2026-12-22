"""
论文第 1 章实验：统计性分析（表 1、表 3）与 13 组控制变量特征筛选（F0–F12）
==========================================================================
对应论文章节：
  - 第 1.1 节（表 1）：ETTh1 严格 6:2:2 划分统计特征
  - 第 1.3 节（表 3）：低频 (>48h)、昼夜 (10–36h)、高频 (<10h) 三频带跨季节相关性漂移诊断
  - 第 1.4 节（特征工程）：基于线性去均值基准 F0 的 13 组控制变量特征筛选实验

用法示例：
  python experiments/ch1_eda_and_features.py --eda-only    # 仅输出第 1 章统计诊断（表 1、表 3）
  python experiments/ch1_eda_and_features.py --summary     # 输出表 1、表 3 及已保存的特征筛选结果
  python experiments/ch1_eda_and_features.py --run         # 完整重跑 13 组特征筛选（seed=42）
"""

import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", category=UserWarning)

from experiments.common import (
    CAL_DIMS,
    COLS,
    DATA_ROOT,
    PHYS_DIMS,
    RESULTS_DIR,
    load_json,
    save_json,
)
from engine.trainer import train_single_run


# =============================================================================
# 1.1 & 1.3 节：数据集统计与分频带相关性诊断
# =============================================================================
def band_filter(df: pd.DataFrame, lo_h: float, hi_h: float) -> np.ndarray:
    X = df[COLS].values.astype(np.float64)
    X = (X - X.mean(0)) / X.std(0)
    F = np.fft.rfft(X, axis=0)
    freqs = np.fft.rfftfreq(len(X), d=1.0)
    mask = np.zeros_like(freqs, dtype=bool)
    for i, f in enumerate(freqs):
        if f == 0:
            continue
        p = 1.0 / f
        if lo_h <= p <= hi_h:
            mask[i] = True
    return np.fft.irfft(np.where(mask[:, None], F, 0), n=len(X), axis=0)


def run_eda_diagnostics() -> None:
    """复现表 1（数据集统计特征）与表 3（三频带跨季节相关性对比）。"""
    tr = pd.read_csv(DATA_ROOT / "train_set.csv")
    va = pd.read_csv(DATA_ROOT / "validation_set.csv")
    te = pd.read_csv(DATA_ROOT / "test_set.csv")

    print("\n" + "=" * 96)
    print("  [表 1] ETTh1 数据集统计特征（严格 6:2:2 划分）")
    print("=" * 96)
    for label, df in [("训练集 train_set.csv", tr), ("验证集 validation_set.csv", va), ("测试集 test_set.csv", te)]:
        n = len(df)
        w96, w336 = n - 96 - 96 + 1, n - 96 - 336 + 1
        ot = df["OT"].values
        print(
            f"  {label:<26s} | 步数={n:>5d} | {df['date'].iloc[0][:10]} -> {df['date'].iloc[-1][:10]} "
            f"| 窗口(96/336)={w96}/{w336} | OT={ot.mean():.2f}±{ot.std(ddof=1):.2f}°C "
            f"[{ot.min():+.2f}, {ot.max():+.2f}]"
        )

    print("\n" + "=" * 96)
    print("  [表 3] ETTh1 三个正交频带下训练集与测试集的跨变量相关系数对比 (Train -> Test)")
    print("=" * 96)
    triu = np.triu_indices(len(COLS), k=1)
    for band_name, (lo, hi) in [
        ("低频趋势带 (>48h)", (48, 1e9)),
        ("昼夜周期带 (10-36h)", (10, 36)),
        ("高频波动带 (<10h)", (0, 10)),
    ]:
        r_tr = np.corrcoef(band_filter(tr, lo, hi).T)
        r_te = np.corrcoef(band_filter(te, lo, hi).T)
        mean_shift = float(np.mean(np.abs(r_tr[triu] - r_te[triu])))
        print(
            f"  {band_name:<20s} | 21对均值|Δr|={mean_shift:.3f} "
            f"| HUFL<->OT: {r_tr[0, 6]:+.3f}->{r_te[0, 6]:+.3f} "
            f"| HULL<->OT: {r_tr[1, 6]:+.3f}->{r_te[1, 6]:+.3f} "
            f"| LUFL<->OT: {r_tr[4, 6]:+.3f}->{r_te[4, 6]:+.3f} "
            f"| HUFL<->MUFL: {r_tr[0, 2]:+.3f}->{r_te[0, 2]:+.3f}"
        )
    print("=" * 96 + "\n")


# =============================================================================
# 1.4 节：线性基准 F0 与 13 组控制变量特征筛选
# =============================================================================
class FeatureSelectionProbe(nn.Module):
    """第 1.4 节控制变量特征筛选基准模型 (F0)：逐窗口去均值 + 共享线性层 + 零初始化候选特征注入。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        d_cal: int = 0,
        d_phys: int = 0,
        use_global_cycle: bool = False,
        cycle_len: int = 24,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.d_cal = d_cal
        self.d_phys = d_phys
        self.use_global_cycle = use_global_cycle
        self.cycle_len = cycle_len

        if self.use_global_cycle:
            self.cycle_bank = nn.Parameter(torch.zeros(cycle_len, num_features))

        self.base_linear = nn.Linear(seq_len, pred_len)
        nn.init.constant_(self.base_linear.weight, 1.0 / seq_len)
        nn.init.zeros_(self.base_linear.bias)

        if d_cal > 0:
            self.cal_head = nn.Sequential(
                nn.Linear(d_cal, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, num_features),
            )
            nn.init.zeros_(self.cal_head[-1].weight)
            nn.init.zeros_(self.cal_head[-1].bias)

        if d_phys > 0:
            self.phys_ch = nn.Linear(d_phys, num_features)
            self.phys_time = nn.Sequential(
                nn.Linear(seq_len, 16),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(16, pred_len),
            )
            nn.init.zeros_(self.phys_time[-1].weight)
            nn.init.zeros_(self.phys_time[-1].bias)

    def forward(self, x: torch.Tensor, aux=None) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True).detach()
        xc = x - mean

        if self.use_global_cycle and aux is not None:
            k_in = "hod_in" if self.cycle_len == 24 else "how_in"
            k_out = "hod_out" if self.cycle_len == 24 else "how_out"
            c_in = self.cycle_bank[aux[k_in]]
            c_out = self.cycle_bank[aux[k_out]]
            xc = xc - c_in
        else:
            c_out = 0.0

        y = self.base_linear(xc.permute(0, 2, 1)).permute(0, 2, 1) + c_out

        if self.d_cal > 0 and aux is not None:
            y = y + self.cal_head(aux["y_cal"])

        if self.d_phys > 0 and aux is not None:
            xp = aux["x_phys"]
            xp = xp - xp.mean(dim=1, keepdim=True).detach()
            hp = self.phys_ch(xp).permute(0, 2, 1)
            y = y + self.phys_time(hp).permute(0, 2, 1)

        return y + mean


FEATURE_EXPERIMENTS = [
    ("F0_Raw7_Only",         [],                     [],                                             False, 24),
    ("F1_+Global24h_Cycle",  [],                     [],                                             True,  24),
    ("F2_+Global168h_Cycle", [],                     [],                                             True,  168),
    ("F3_+Cal_HoD",          ["cal_hod"],            [],                                             False, 24),
    ("F4_+Cal_HoD_DoW",      ["cal_hod", "cal_dow"], [],                                             False, 24),
    ("F5_+Cal_Month(Neg)",   ["cal_hod", "cal_month"], [],                                           False, 24),
    ("F6_+ApparentPower",    [],                     ["apparent_power"],                             False, 24),
    ("F7_+LoadDiff",         [],                     ["load_diff"],                                  False, 24),
    ("F8_+ThermalEMA",       [],                     ["thermal_ema"],                                False, 24),
    ("F9_+CausalDyn",        [],                     ["causal_dyn"],                                 False, 24),
    ("F10_G24+PhysAll",      [],                     ["apparent_power", "load_diff", "thermal_ema"], True,  24),
    ("F11_G24+HoD+Phys",     ["cal_hod"],            ["apparent_power", "load_diff", "thermal_ema"], True,  24),
    ("F12_G24+HoD+DoW+Phys", ["cal_hod", "cal_dow"], ["apparent_power", "load_diff", "thermal_ema"], True,  24),
]


def run_feature_selection(horizons=(96, 336)) -> dict:
    results = {}
    for O in horizons:
        results[str(O)] = {}
        print(f"\n{'=' * 96}", flush=True)
        print(f"  [第 1.4 节：特征筛选] ETTh1 I=96 -> O={O} (seed=42)", flush=True)
        print(f"{'=' * 96}", flush=True)
        for name, c_grps, p_grps, use_gc, c_len in FEATURE_EXPERIMENTS:
            d_cal = sum(CAL_DIMS[g] for g in c_grps)
            d_phys = sum(PHYS_DIMS[g] for g in p_grps)
            r = train_single_run(
                model_fn=lambda O=O, d_cal=d_cal, d_phys=d_phys, use_gc=use_gc, c_len=c_len: FeatureSelectionProbe(
                    seq_len=96, pred_len=O, num_features=7,
                    d_cal=d_cal, d_phys=d_phys,
                    use_global_cycle=use_gc, cycle_len=c_len,
                ),
                data_dir=str(DATA_ROOT),
                seq_len=96, pred_len=O, batch_size=32, epochs=25,
                lr=2e-3, weight_decay=5e-4, patience=6, seed=42,
                return_aux=True, cal_groups=c_grps, phys_groups=p_grps,
            )
            results[str(O)][name] = {
                "val_mse": r["best_val_mse"],
                "test_mse": r["test_mse"],
                "test_mae": r["test_mae"],
                "ot_mae_phys": r["test_ot_mae_phys"],
                "per_ch_mse": [round(v, 4) for v in r["per_ch_mse"]],
            }
            print(
                f"  {name:<22s} | ValMSE={r['best_val_mse']:.4f} | TestMSE={r['test_mse']:.4f} "
                f"| TestMAE={r['test_mae']:.4f} | OT={r['test_ot_mae_phys']:.2f}°C",
                flush=True,
            )

    out_path = RESULTS_DIR / "stage1_feature_selection.json"
    save_json(out_path, results)
    print(f"\nSaved feature selection results to {out_path}", flush=True)
    return results


def print_feature_summary() -> None:
    fs = load_json(RESULTS_DIR / "stage1_feature_selection.json")
    if not fs:
        print("未找到特征筛选日志 results/stage1_feature_selection.json，请先使用 --run 执行。")
        return
    b96 = fs["96"]["F0_Raw7_Only"]["test_mse"]
    b336 = fs["336"]["F0_Raw7_Only"]["test_mse"]
    print("=" * 96)
    print("  [第 1.4 节] 13 组控制变量特征筛选结果汇总（相对基准 F0 的测试集 ΔMSE）")
    print("=" * 96)
    print(f"  {'实验组':<22s} | {'O=96 Val':<9s} | {'O=96 Test (Δ)':<20s} | {'O=336 Val':<9s} | {'O=336 Test (Δ)'}")
    print(f"  {'-' * 90}")
    for name, _, _, _, _ in FEATURE_EXPERIMENTS:
        r96, r336 = fs["96"][name], fs["336"][name]
        print(
            f"  {name:<22s} | {r96['val_mse']:<9.4f} | {r96['test_mse']:.4f} ({r96['test_mse'] - b96:+.4f})   "
            f"| {r336['val_mse']:<9.4f} | {r336['test_mse']:.4f} ({r336['test_mse'] - b336:+.4f})"
        )
    print("=" * 96 + "\n")


def main():
    parser = argparse.ArgumentParser(description="论文第 1 章：统计诊断与特征筛选实验")
    parser.add_argument("--eda-only", action="store_true", help="仅运行第 1.1/1.3 节统计诊断")
    parser.add_argument("--summary", action="store_true", help="输出统计诊断与已保存的特征筛选结果")
    parser.add_argument("--run", action="store_true", help="重跑全部 13 组特征筛选实验")
    args = parser.parse_args()

    run_eda_diagnostics()
    if args.run:
        run_feature_selection()
    elif args.summary or not args.eda_only:
        print_feature_summary()


if __name__ == "__main__":
    main()
