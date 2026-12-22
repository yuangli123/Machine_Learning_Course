"""
论文第 2 章实验（问题一）：基于长短期记忆网络 (LSTM) 的三代建模与特征对照
=========================================================================
对应论文表 4 (tab:q1_lstm)：
  - 基准模型：LSTM-v1 (MultivariateLSTM)
  - 改进一  ：LSTM-v2 (DeepResBiLSTMAttn，深层残差双向 LSTM)
  - 改进二  ：LSTM-v3 (SegDecompBiLSTM，分段门控双向 LSTM)
  - 特征对照：单种子 (seed=42) Pure7 vs. +Feat 对比

用法示例：
  python experiments/ch2_problem1_lstm.py --summary   # 从已保存日志输出表 4
  python experiments/ch2_problem1_lstm.py --run       # 完整重跑问题一 5 种子实验
"""

import argparse
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from experiments.common import (
    BEST_CAL_GROUPS,
    BEST_PHYS_GROUPS,
    CAL_DIMS,
    FIVE_SEEDS,
    HORIZONS,
    PHASE2_DIR,
    PHYS_DIMS,
    RESULTS_DIR,
    load_json,
    print_metric_table,
    run_specs,
)
from models import LSTMv1, LSTMv2, LSTMv3


def get_lstm_v1_specs(pred_len: int):
    return {
        "LSTM": {
            "builder": lambda: LSTMv1(
                seq_len=96, pred_len=pred_len, num_features=7,
                hidden_size=128, num_layers=2, dropout=0.15, use_revin=False,
            ),
            "lr": 1e-3, "weight_decay": 1e-4, "epochs": 25, "patience": 6,
            "batch_size": 32, "use_dual_loss": False,
        },
    }


def get_lstm_upgraded_specs(pred_len: int):
    d_cal = sum(CAL_DIMS[g] for g in BEST_CAL_GROUPS)
    d_phys = sum(PHYS_DIMS[g] for g in BEST_PHYS_GROUPS)
    return {
        "LSTM-v2_DeepRes": {
            "builder": lambda: LSTMv2(
                seq_len=96, pred_len=pred_len, num_features=7,
                d_model=256, num_layers=3, nhead=8, dropout=0.2,
                d_cal=d_cal, d_phys=d_phys, use_global_cycle=True,
            ),
            "lr": 6e-4, "weight_decay": 3e-4, "epochs": 25, "patience": 6,
            "batch_size": 32, "return_aux": True,
            "cal_groups": BEST_CAL_GROUPS, "phys_groups": BEST_PHYS_GROUPS,
            "use_dual_loss": True, "freq_weight": 0.15, "sparse_weight": 0.0,
            "warmup_epochs": 2, "ema_decay": 0.995,
        },
        "LSTM-v3_SegDecomp": {
            "builder": lambda: LSTMv3(
                seq_len=96, pred_len=pred_len, num_features=7,
                seg_len=8, d_model=192, num_layers=2, dropout=0.2,
                use_global_cycle=True, d_cal=0, d_phys=0,
            ),
            "lr": 8e-4, "weight_decay": 5e-4, "epochs": 28, "patience": 6,
            "batch_size": 32, "return_aux": True,
            "cal_groups": BEST_CAL_GROUPS, "phys_groups": [],
            "use_dual_loss": True, "freq_weight": 0.15, "sparse_weight": 0.0,
            "warmup_epochs": 2, "ema_decay": 0.995,
        },
    }


def get_lstm_feat_ablation_specs(pred_len: int):
    up = get_lstm_upgraded_specs(pred_len)
    return {
        "LSTM-v2_DeepRes(Pure7)": {
            "builder": lambda: LSTMv2(
                seq_len=96, pred_len=pred_len, num_features=7,
                d_model=256, num_layers=3, nhead=8, dropout=0.2,
                d_cal=0, d_phys=0, use_global_cycle=False,
            ),
            "lr": 6e-4, "weight_decay": 3e-4, "epochs": 25, "patience": 6,
            "batch_size": 32, "return_aux": False, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": True, "freq_weight": 0.15, "sparse_weight": 0.0,
            "warmup_epochs": 2, "ema_decay": 0.995,
        },
        "LSTM-v2_DeepRes(+Feat)": up["LSTM-v2_DeepRes"],
        "LSTM-v3_SegDecomp(Pure7)": {
            "builder": lambda: LSTMv3(
                seq_len=96, pred_len=pred_len, num_features=7,
                seg_len=8, d_model=192, num_layers=2, dropout=0.2,
                use_global_cycle=False, d_cal=0, d_phys=0,
            ),
            "lr": 8e-4, "weight_decay": 5e-4, "epochs": 28, "patience": 6,
            "batch_size": 32, "return_aux": False, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": True, "freq_weight": 0.15, "sparse_weight": 0.0,
            "warmup_epochs": 2, "ema_decay": 0.995,
        },
        "LSTM-v3_SegDecomp(+Feat)": up["LSTM-v3_SegDecomp"],
    }


def print_summary() -> None:
    p1 = load_json(RESULTS_DIR / "main_results.json")
    p2 = load_json(PHASE2_DIR / "stage4_final_5seed_results.json")
    s2 = load_json(PHASE2_DIR / "stage2_lstm_trans_results.json")
    rows = [
        ("LSTM-v1 (基准)", p1["96"]["LSTM"], p1["336"]["LSTM"]),
        ("LSTM-v2 (深层残差)", p2["96"]["LSTM-v2_DeepRes"], p2["336"]["LSTM-v2_DeepRes"]),
        ("LSTM-v3 (分段门控)", p2["96"]["LSTM-v3_SegDecomp"], p2["336"]["LSTM-v3_SegDecomp"]),
    ]
    print_metric_table("表 4：问题一 (LSTM) 三代演进 5 种子测试结果", rows)
    if s2:
        print("  [单种子 seed=42 特征对照 Pure7 -> +Feat]")
        for tag, base_key in [("LSTM-v2", "LSTM-v2_DeepRes"), ("LSTM-v3", "LSTM-v3_SegDecomp")]:
            p96 = s2["96"][f"{base_key}(Pure7)"]["test_mse_mean"]
            f96 = s2["96"][f"{base_key}(+Feat)"]["test_mse_mean"]
            p336 = s2["336"][f"{base_key}(Pure7)"]["test_mse_mean"]
            f336 = s2["336"][f"{base_key}(+Feat)"]["test_mse_mean"]
            print(f"    {tag}: O=96 MSE {p96:.4f} -> {f96:.4f} | O=336 MSE {p336:.4f} -> {f336:.4f}")
        print()


def main():
    parser = argparse.ArgumentParser(description="论文第 2 章（问题一）：LSTM 建模实验")
    parser.add_argument("--run", action="store_true", help="运行 5 种子训练")
    parser.add_argument("--include-feat-ablation", action="store_true", help="额外运行单种子 Pure7 vs +Feat 对照")
    parser.add_argument("--summary", action="store_true", help="仅打印表 4 汇总")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--seeds", type=int, nargs="+", default=FIVE_SEEDS)
    args = parser.parse_args()

    if args.run:
        run_specs("问题一：LSTM-v1", get_lstm_v1_specs, args.horizons, args.seeds,
                  RESULTS_DIR / "main_results.json", pred_dir=RESULTS_DIR / "preds")
        run_specs("问题一：LSTM-v2/v3", get_lstm_upgraded_specs, args.horizons, args.seeds,
                  PHASE2_DIR / "stage4_final_5seed_results.json", pred_dir=PHASE2_DIR / "preds")
        if args.include_feat_ablation:
            run_specs("问题一：单种子特征对照", get_lstm_feat_ablation_specs, args.horizons, [42],
                      PHASE2_DIR / "stage2_lstm_trans_results.json")
    print_summary()


if __name__ == "__main__":
    main()
