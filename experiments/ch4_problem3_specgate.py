"""
论文第 4 章实验（问题三）：频谱门控网络 (SpecGate-Net) 演进、消融与物理解析
============================================================================
对应论文表 7 (tab:q3_explore) 与表 8 (tab:ablation)：
  - 第 4.1 节：SpecGate-Net v1 基准模型（含 seed=42 频域门控与复数矩阵导出）
  - 第 4.2 节：三条探索路径 — SpecGate-Net v2、WaveKAN-Mix、SpecSSM-Net
  - 第 4.3 节：最终双流架构 — SpecGate-Net v3-Lite、SpecGate-Net v3 (MSE)、SpecGate-Net v3 (Huber)
  - 第 4.4 节：6 组核心机制消融实验 + SpecGate-Net v3 (O=336, seed=42) 内部物理表征导出

用法示例：
  python experiments/ch4_problem3_specgate.py --summary                 # 输出表 7 与表 8
  python experiments/ch4_problem3_specgate.py --run --part all          # 完整重跑第 4 章全部实验
  python experiments/ch4_problem3_specgate.py --run --part artifacts    # 仅导出 v3 物理可解释性矩阵
"""

import argparse
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from experiments.common import (
    DATA_ROOT,
    FIVE_SEEDS,
    HORIZONS,
    PHASE2_DIR,
    RESULTS_DIR,
    load_json,
    print_metric_table,
    run_specs,
)
from engine.trainer import train_single_run
from models import SpecGateNetV1, SpecGateNetV2, SpecGateNetV3, SpecSSMNet, WaveKANMix


def get_v1_specs(pred_len: int):
    return {
        "SpecGate-Net": {
            "builder": lambda: SpecGateNetV1(
                seq_len=96, pred_len=pred_len, num_features=7,
                low_cut=3, mid_cut=13, dropout=0.15,
                norm_mode="center", use_low_ac_cd=True,
                use_complex_cd=True, use_high_denoise=True, use_horizon_gate=True,
            ),
            "lr": 2e-3, "weight_decay": 5e-4, "epochs": 30, "patience": 7,
            "batch_size": 32, "use_dual_loss": True, "freq_weight": 0.15, "sparse_weight": 2e-3,
        },
    }


def get_exploration_specs(pred_len: int):
    """第 4.2 节三条探索路径（其中 v2 为单种子探索，WaveKAN-Mix 与 SpecSSM-Net 纳入 5 种子对照）。"""
    return {
        "WaveKAN-Mix": {
            "builder": lambda: WaveKANMix(
                seq_len=96, pred_len=pred_len, num_features=7,
                degree=4, d_sub=32, dropout=0.15, use_global_cycle=True, d_cal=0, d_phys=0,
            ),
            "lr": 1.5e-3, "weight_decay": 5e-4, "epochs": 35, "patience": 8,
            "batch_size": 32, "return_aux": True, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": True, "freq_weight": 0.15, "sparse_weight": 0.0,
            "warmup_epochs": 2, "ema_decay": 0.995,
        },
        "SpecSSM-Net": {
            "builder": lambda: SpecSSMNet(
                seq_len=96, pred_len=pred_len, num_features=7,
                state_dim=16, dropout=0.15, use_global_cycle=True, d_cal=0, d_phys=0,
            ),
            "lr": 1.5e-3, "weight_decay": 5e-4, "epochs": 35, "patience": 8,
            "batch_size": 32, "return_aux": True, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": True, "freq_weight": 0.15, "sparse_weight": 2e-3,
            "warmup_epochs": 2, "ema_decay": 0.995,
        },
    }


def get_v2_explore_specs(pred_len: int):
    return {
        "SpecGate-v2(+G24)": {
            "builder": lambda: SpecGateNetV2(
                seq_len=96, pred_len=pred_len, num_features=7,
                dropout=0.15, use_global_cycle=True, use_robust_anchor=True,
                use_channel_adapt=True, use_complex_cd=True, use_low_ac_cd=True,
                use_high_denoise=True, use_horizon_gate=True, d_cal=0, d_phys=0,
            ),
            "lr": 2e-3, "weight_decay": 5e-4, "epochs": 35, "patience": 8,
            "batch_size": 32, "return_aux": True, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": True, "freq_weight": 0.15, "sparse_weight": 2e-3,
            "warmup_epochs": 2, "ema_decay": 0.995,
        },
    }


def get_v3_specs(pred_len: int):
    """第 4.3 节最终方案：v3-Lite、v3 (MSE) 与主模型 v3 (Huber)。"""
    return {
        "SpecGate-Pro(Lite)": {
            "builder": lambda: SpecGateNetV3(
                seq_len=96, pred_len=pred_len, num_features=7,
                d_model=64, num_blocks=0, d_ff=128, dropout=0.20,
                use_global_cycle=True, use_seg_mixer=False, d_phys=0,
            ),
            "lr": 2.0e-3, "weight_decay": 1e-3, "epochs": 35, "patience": 7,
            "batch_size": 32, "return_aux": True, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": True, "freq_weight": 0.20, "sparse_weight": 2e-3,
            "time_loss": "mse", "warmup_epochs": 2, "ema_decay": 0.995,
        },
        "SpecGate-Pro(MSE)": {
            "builder": lambda: SpecGateNetV3(
                seq_len=96, pred_len=pred_len, num_features=7,
                d_model=64, num_blocks=2, d_ff=128, dropout=0.25,
                use_global_cycle=True, use_seg_mixer=True, d_phys=0,
            ),
            "lr": 1.5e-3, "weight_decay": 1e-3, "epochs": 35, "patience": 7,
            "batch_size": 32, "return_aux": True, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": True, "freq_weight": 0.20, "sparse_weight": 2e-3,
            "time_loss": "mse", "warmup_epochs": 2, "ema_decay": 0.995,
        },
        "SpecGate-Pro(Huber)": {
            "builder": lambda: SpecGateNetV3(
                seq_len=96, pred_len=pred_len, num_features=7,
                d_model=64, num_blocks=2, d_ff=128, dropout=0.25,
                use_global_cycle=True, use_seg_mixer=True, d_phys=0,
            ),
            "lr": 1.5e-3, "weight_decay": 1e-3, "epochs": 35, "patience": 7,
            "batch_size": 32, "return_aux": True, "cal_groups": [], "phys_groups": [],
            "use_dual_loss": True, "freq_weight": 0.20, "sparse_weight": 2e-3,
            "time_loss": "huber", "warmup_epochs": 2, "ema_decay": 0.995,
        },
    }


def get_ablation_specs(pred_len: int):
    """第 4.4 节表 8 的 6 组反向消融对照实验。"""
    base_cfg = {
        "lr": 2e-3, "weight_decay": 5e-4, "epochs": 30, "patience": 7,
        "batch_size": 32, "use_dual_loss": True, "freq_weight": 0.15, "sparse_weight": 2e-3,
    }
    return {
        "w/o_DC_Center": {
            **base_cfg,
            "builder": lambda: SpecGateNetV1(
                seq_len=96, pred_len=pred_len, num_features=7,
                norm_mode="none", use_low_ac_cd=True, use_complex_cd=True,
                use_high_denoise=True, use_horizon_gate=True,
            ),
        },
        "w/_Full_RevIN": {
            **base_cfg,
            "builder": lambda: SpecGateNetV1(
                seq_len=96, pred_len=pred_len, num_features=7,
                norm_mode="revin", use_low_ac_cd=True, use_complex_cd=True,
                use_high_denoise=True, use_horizon_gate=True,
            ),
        },
        "w/o_ComplexCD": {
            **base_cfg,
            "builder": lambda: SpecGateNetV1(
                seq_len=96, pred_len=pred_len, num_features=7,
                norm_mode="center", use_low_ac_cd=True, use_complex_cd=False,
                use_high_denoise=True, use_horizon_gate=True,
            ),
        },
        "w/o_LowAC_CD": {
            **base_cfg,
            "builder": lambda: SpecGateNetV1(
                seq_len=96, pred_len=pred_len, num_features=7,
                norm_mode="center", use_low_ac_cd=False, use_complex_cd=True,
                use_high_denoise=True, use_horizon_gate=True,
            ),
        },
        "w/o_HF_Gate": {
            **base_cfg,
            "builder": lambda: SpecGateNetV1(
                seq_len=96, pred_len=pred_len, num_features=7,
                norm_mode="center", use_low_ac_cd=True, use_complex_cd=True,
                use_high_denoise=False, use_horizon_gate=False,
            ),
        },
        "w/o_FreqLoss": {
            **base_cfg,
            "use_dual_loss": False, "freq_weight": 0.0, "sparse_weight": 0.0,
            "builder": lambda: SpecGateNetV1(
                seq_len=96, pred_len=pred_len, num_features=7,
                norm_mode="center", use_low_ac_cd=True, use_complex_cd=True,
                use_high_denoise=True, use_horizon_gate=True,
            ),
        },
    }


def export_v3_interpretability_artifacts():
    """导出主模型 SpecGate-Net v3 (O=336, seed=42) 的四类内部物理表征至 results/phase2/artifacts/。"""
    art_path = PHASE2_DIR / "artifacts" / "SpecGate-Pro_O336_seed42.npz"
    res = train_single_run(
        model_fn=lambda: SpecGateNetV3(
            seq_len=96, pred_len=336, num_features=7,
            d_model=64, num_blocks=2, d_ff=128, dropout=0.25,
            use_global_cycle=True, use_seg_mixer=True, d_phys=0,
        ),
        data_dir=str(DATA_ROOT),
        seq_len=96, pred_len=336, batch_size=32, epochs=35, patience=7, seed=42,
        lr=1.5e-3, weight_decay=1e-3, use_dual_loss=True, freq_weight=0.20,
        sparse_weight=2e-3, time_loss="huber", return_aux=True,
        cal_groups=[], phys_groups=[], warmup_epochs=2, ema_decay=0.995,
        save_artifact_path=art_path,
    )
    print(
        f"Exported SpecGate-Net v3 (O=336) interpretability artifacts to {art_path} "
        f"| MSE={res['test_mse']:.4f}, MAE={res['test_mae']:.4f}",
        flush=True,
    )


def print_summary() -> None:
    p1 = load_json(RESULTS_DIR / "main_results.json")
    ab = load_json(RESULTS_DIR / "ablation_results.json")
    s3 = load_json(PHASE2_DIR / "stage3_original_explore_results.json")
    p2 = load_json(PHASE2_DIR / "stage4_final_5seed_results.json")

    rows = [
        ("SpecGate-Net v1", p1["96"]["SpecGate-Net"], p1["336"]["SpecGate-Net"]),
        ("SpecGate-Net v2 (1-seed)", s3["96"]["SpecGate-v2(+G24)"], s3["336"]["SpecGate-v2(+G24)"]),
        ("WaveKAN-Mix", p2["96"]["WaveKAN-Mix"], p2["336"]["WaveKAN-Mix"]),
        ("SpecSSM-Net", p2["96"]["SpecSSM-Net"], p2["336"]["SpecSSM-Net"]),
        ("SpecGate-Net v3-Lite", p2["96"]["SpecGate-Pro(Lite)"], p2["336"]["SpecGate-Pro(Lite)"]),
        ("SpecGate-Net v3 (MSE)", p2["96"]["SpecGate-Pro(MSE)"], p2["336"]["SpecGate-Pro(MSE)"]),
        ("SpecGate-Net v3 (Huber)", p2["96"]["SpecGate-Pro(Huber)"], p2["336"]["SpecGate-Pro(Huber)"]),
    ]
    print_metric_table("表 7：问题三 (SpecGate-Net) 演进与探索实验结果对比", rows)

    if ab:
        base96 = p1["96"]["SpecGate-Net"]["test_mse_mean"]
        base336 = p1["336"]["SpecGate-Net"]["test_mse_mean"]
        print("=" * 98)
        print("  表 8：各组件消融实验（相对基准 SpecGate-Net v1 的 ΔMSE）")
        print("=" * 98)
        ab_items = [
            ("去除窗口去均值", "w/o_DC_Center"),
            ("改用标准 RevIN", "w/_Full_RevIN"),
            ("去除复数相位混合", "w/o_ComplexCD"),
            ("去除低频通道混合", "w/o_LowAC_CD"),
            ("去除高频降噪与门控", "w/o_HF_Gate"),
            ("去除频域损失", "w/o_FreqLoss"),
        ]
        for label, key in ab_items:
            r96, r336 = ab["96"][key], ab["336"][key]
            print(
                f"  {label:<18s} | O=96 MSE={r96['test_mse_mean']:.4f}±{r96['test_mse_std']:.4f} "
                f"({r96['test_mse_mean'] - base96:+.4f}) "
                f"| O=336 MSE={r336['test_mse_mean']:.4f}±{r336['test_mse_std']:.4f} "
                f"({r336['test_mse_mean'] - base336:+.4f})"
            )
        print("=" * 98 + "\n")


def main():
    parser = argparse.ArgumentParser(description="论文第 4 章（问题三）：SpecGate-Net 建模、消融与物理解析")
    parser.add_argument("--run", action="store_true", help="运行训练")
    parser.add_argument(
        "--part",
        type=str,
        default="all",
        choices=["all", "v1", "explore", "v3", "ablation", "artifacts"],
    )
    parser.add_argument("--summary", action="store_true", help="仅打印表 7 与表 8 汇总")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--seeds", type=int, nargs="+", default=FIVE_SEEDS)
    args = parser.parse_args()

    if args.run:
        if args.part in ("all", "v1"):
            run_specs("问题三：SpecGate-Net v1", get_v1_specs, args.horizons, args.seeds,
                      RESULTS_DIR / "main_results.json", pred_dir=RESULTS_DIR / "preds",
                      artifact_dir=RESULTS_DIR / "artifacts", artifact_models={"SpecGate-Net"})
        if args.part in ("all", "explore"):
            run_specs("问题三：SpecGate-Net v2 (单种子)", get_v2_explore_specs, args.horizons, [42],
                      PHASE2_DIR / "stage3_original_explore_results.json")
            run_specs("问题三：WaveKAN-Mix & SpecSSM-Net", get_exploration_specs, args.horizons, args.seeds,
                      PHASE2_DIR / "stage4_final_5seed_results.json", pred_dir=PHASE2_DIR / "preds")
        if args.part in ("all", "v3"):
            run_specs("问题三：SpecGate-Net v3 系列", get_v3_specs, args.horizons, args.seeds,
                      PHASE2_DIR / "stage4_final_5seed_results.json", pred_dir=PHASE2_DIR / "preds")
        if args.part in ("all", "ablation"):
            run_specs("问题三：6 组组件消融", get_ablation_specs, args.horizons, args.seeds,
                      RESULTS_DIR / "ablation_results.json")
        if args.part in ("all", "artifacts"):
            export_v3_interpretability_artifacts()
    print_summary()


if __name__ == "__main__":
    main()
