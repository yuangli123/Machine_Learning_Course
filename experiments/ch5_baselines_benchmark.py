"""
论文第 5 章实验：5 个公开前沿基线复现与三类方法综合横向对比（表 9）
===================================================================
对应论文表 9 (tab:core_compare)：
  - 公开前沿基线：DLinear、PatchTST、iTransformer、TimeMixer、CycleNet_MLP
  - 横向汇总对比：LSTM-v1/v3、Trans-v1/v3、5 个公开基线、SpecGate-Net v3-Lite & v3

用法示例：
  python experiments/ch5_baselines_benchmark.py --summary   # 输出表 9 完整横向对比
  python experiments/ch5_baselines_benchmark.py --run       # 重跑 5 个公开基线的 5 种子实验
"""

import argparse
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from experiments.common import (
    FIVE_SEEDS,
    HORIZONS,
    PHASE2_DIR,
    RESULTS_DIR,
    load_json,
    print_metric_table,
    run_specs,
)
from models import CycleNet, DLinear, PatchTST, TimeMixer, iTransformer


def get_classic_baseline_specs(pred_len: int):
    return {
        "DLinear": {
            "builder": lambda: DLinear(seq_len=96, pred_len=pred_len, num_features=7, kernel_size=25, individual=False),
            "lr": 2e-3, "weight_decay": 1e-4, "epochs": 30, "patience": 7,
            "batch_size": 32, "use_dual_loss": False,
        },
        "PatchTST": {
            "builder": lambda: PatchTST(
                seq_len=96, pred_len=pred_len, num_features=7,
                patch_len=16, stride=8, d_model=128, nhead=4, e_layers=2, dim_feedforward=256, dropout=0.2,
            ),
            "lr": 5e-4, "weight_decay": 1e-4, "epochs": 25, "patience": 6,
            "batch_size": 32, "use_dual_loss": False,
        },
        "iTransformer": {
            "builder": lambda: iTransformer(
                seq_len=96, pred_len=pred_len, num_features=7,
                d_model=128, nhead=4, e_layers=2, dim_feedforward=256, dropout=0.2,
            ),
            "lr": 5e-4, "weight_decay": 1e-4, "epochs": 25, "patience": 6,
            "batch_size": 32, "use_dual_loss": False,
        },
    }


def get_recent_baseline_specs(pred_len: int):
    return {
        "CycleNet_MLP": {
            "builder": lambda: CycleNet(
                seq_len=96, pred_len=pred_len, num_features=7,
                cycle_len=24, d_model=256, use_mlp=True, dropout=0.15,
            ),
            "lr": 2e-3, "weight_decay": 5e-4, "epochs": 30, "patience": 7,
            "batch_size": 32, "return_aux": True, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": False,
        },
        "TimeMixer": {
            "builder": lambda: TimeMixer(
                seq_len=96, pred_len=pred_len, num_features=7,
                down_sampling_layers=2, d_model=32, e_layers=2, dropout=0.15,
            ),
            "lr": 1e-3, "weight_decay": 5e-4, "epochs": 30, "patience": 7,
            "batch_size": 32, "return_aux": False, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": False,
        },
    }


def print_summary() -> None:
    p1 = load_json(RESULTS_DIR / "main_results.json")
    p2 = load_json(PHASE2_DIR / "stage4_final_5seed_results.json")

    rows = [
        ("LSTM-v1", p1["96"]["LSTM"], p1["336"]["LSTM"]),
        ("LSTM-v3", p2["96"]["LSTM-v3_SegDecomp"], p2["336"]["LSTM-v3_SegDecomp"]),
        ("Trans-v1", p1["96"]["Transformer"], p1["336"]["Transformer"]),
        ("Trans-v3", p2["96"]["Trans-v3_DualAxis"], p2["336"]["Trans-v3_DualAxis"]),
        ("DLinear", p1["96"]["DLinear"], p1["336"]["DLinear"]),
        ("PatchTST", p1["96"]["PatchTST"], p1["336"]["PatchTST"]),
        ("iTransformer", p1["96"]["iTransformer"], p1["336"]["iTransformer"]),
        ("TimeMixer", p2["96"]["TimeMixer"], p2["336"]["TimeMixer"]),
        ("CycleNet_MLP", p2["96"]["CycleNet_MLP"], p2["336"]["CycleNet_MLP"]),
        ("SpecGate-Net v3-Lite", p2["96"]["SpecGate-Pro(Lite)"], p2["336"]["SpecGate-Pro(Lite)"]),
        ("SpecGate-Net v3", p2["96"]["SpecGate-Pro(Huber)"], p2["336"]["SpecGate-Pro(Huber)"]),
    ]
    print_metric_table("表 9：三类方法与公开前沿基线综合对比（5 种子 Mean±Std）", rows)


def main():
    parser = argparse.ArgumentParser(description="论文第 5 章：公开基线复现与全模型横向汇总")
    parser.add_argument("--run", action="store_true", help="重跑 5 个公开基线的 5 种子实验")
    parser.add_argument("--summary", action="store_true", help="仅打印表 9 横向对比汇总")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--seeds", type=int, nargs="+", default=FIVE_SEEDS)
    args = parser.parse_args()

    if args.run:
        run_specs("第 5 章：DLinear/PatchTST/iTransformer", get_classic_baseline_specs,
                  args.horizons, args.seeds, RESULTS_DIR / "main_results.json", pred_dir=RESULTS_DIR / "preds")
        run_specs("第 5 章：CycleNet/TimeMixer", get_recent_baseline_specs,
                  args.horizons, args.seeds, PHASE2_DIR / "stage4_final_5seed_results.json", pred_dir=PHASE2_DIR / "preds")
    print_summary()


if __name__ == "__main__":
    main()
