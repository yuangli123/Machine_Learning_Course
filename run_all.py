"""
论文全流程统一入口 (Master Pipeline Aligned with Paper Chapters 1–5)
====================================================================
按论文叙述顺序串联全部实验模块与出版级矢量绘图模块：
  - 第 1 章：统计性分析（表 1、表 3）与 13 组特征筛选（experiments/ch1_eda_and_features.py）
  - 第 2 章：问题一 LSTM-v1/v2/v3 实验（表 4，experiments/ch2_problem1_lstm.py）
  - 第 3 章：问题二 Trans-v1/v2/v3 实验（表 5，experiments/ch3_problem2_transformer.py）
  - 第 4 章：问题三 SpecGate-Net 演进、消融与物理解析（表 7–8，experiments/ch4_problem3_specgate.py）
  - 第 5 章：公开前沿基线与全模型横向汇总（表 9，experiments/ch5_baselines_benchmark.py）
  - 全套插图：正文图 1、2、4–10 矢量 PDF 生成（plotting/build_all_figures.py）

用法示例：
  python run_all.py --summary               # 读取已保存日志，按论文顺序打印全部定量表格（表 1、3–5、7–9）
  python run_all.py --figures               # 仅重绘全部 9 幅 Python 论文矢量 PDF 图表
  python run_all.py --train --figures       # 从零完整复现全部训练实验并重新生成全套论文插图
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import (
    ch1_eda_and_features,
    ch2_problem1_lstm,
    ch3_problem2_transformer,
    ch4_problem3_specgate,
    ch5_baselines_benchmark,
)
from experiments.common import FIVE_SEEDS, HORIZONS, PHASE2_DIR, RESULTS_DIR, run_specs


def run_summary_all():
    ch1_eda_and_features.run_eda_diagnostics()
    ch1_eda_and_features.print_feature_summary()
    ch2_problem1_lstm.print_summary()
    ch3_problem2_transformer.print_summary()
    ch4_problem3_specgate.print_summary()
    ch5_baselines_benchmark.print_summary()


def run_train_all(horizons=HORIZONS, seeds=FIVE_SEEDS):
    # Ch. 1: EDA & 13-group feature selection
    ch1_eda_and_features.run_eda_diagnostics()
    ch1_eda_and_features.run_feature_selection(horizons=horizons)

    # Ch. 2: Problem 1 (LSTM-v1/v2/v3 + single-seed feature comparison)
    run_specs("Ch.2 问题一：LSTM-v1", ch2_problem1_lstm.get_lstm_v1_specs, horizons, seeds,
              RESULTS_DIR / "main_results.json", pred_dir=RESULTS_DIR / "preds")
    run_specs("Ch.2 问题一：LSTM-v2/v3", ch2_problem1_lstm.get_lstm_upgraded_specs, horizons, seeds,
              PHASE2_DIR / "stage4_final_5seed_results.json", pred_dir=PHASE2_DIR / "preds")
    run_specs("Ch.2 问题一：特征对照", ch2_problem1_lstm.get_lstm_feat_ablation_specs, horizons, [42],
              PHASE2_DIR / "stage2_lstm_trans_results.json")

    # Ch. 3: Problem 2 (Trans-v1/v2/v3 + single-seed feature comparison)
    run_specs("Ch.3 问题二：Trans-v1", ch3_problem2_transformer.get_trans_v1_specs, horizons, seeds,
              RESULTS_DIR / "main_results.json", pred_dir=RESULTS_DIR / "preds")
    run_specs("Ch.3 问题二：Trans-v2/v3", ch3_problem2_transformer.get_trans_upgraded_specs, horizons, seeds,
              PHASE2_DIR / "stage4_final_5seed_results.json", pred_dir=PHASE2_DIR / "preds")
    run_specs("Ch.3 问题二：特征对照", ch3_problem2_transformer.get_trans_feat_ablation_specs, horizons, [42],
              PHASE2_DIR / "stage2_lstm_trans_results.json")

    # Ch. 4: Problem 3 (SpecGate-Net v1/v2/explorations/v3 + 6 ablations + artifacts)
    run_specs("Ch.4 问题三：SpecGate-Net v1", ch4_problem3_specgate.get_v1_specs, horizons, seeds,
              RESULTS_DIR / "main_results.json", pred_dir=RESULTS_DIR / "preds",
              artifact_dir=RESULTS_DIR / "artifacts", artifact_models={"SpecGate-Net"})
    run_specs("Ch.4 问题三：SpecGate-Net v2", ch4_problem3_specgate.get_v2_explore_specs, horizons, [42],
              PHASE2_DIR / "stage3_original_explore_results.json")
    run_specs("Ch.4 问题三：探索路径", ch4_problem3_specgate.get_exploration_specs, horizons, seeds,
              PHASE2_DIR / "stage4_final_5seed_results.json", pred_dir=PHASE2_DIR / "preds")
    run_specs("Ch.4 问题三：SpecGate-Net v3 系列", ch4_problem3_specgate.get_v3_specs, horizons, seeds,
              PHASE2_DIR / "stage4_final_5seed_results.json", pred_dir=PHASE2_DIR / "preds")
    run_specs("Ch.4 问题三：6 组消融实验", ch4_problem3_specgate.get_ablation_specs, horizons, seeds,
              RESULTS_DIR / "ablation_results.json")
    ch4_problem3_specgate.export_v3_interpretability_artifacts()

    # Ch. 5: Public SOTA Baselines
    run_specs("Ch.5 公开基线：DLinear/PatchTST/iTransformer", ch5_baselines_benchmark.get_classic_baseline_specs,
              horizons, seeds, RESULTS_DIR / "main_results.json", pred_dir=RESULTS_DIR / "preds")
    run_specs("Ch.5 公开基线：CycleNet/TimeMixer", ch5_baselines_benchmark.get_recent_baseline_specs,
              horizons, seeds, PHASE2_DIR / "stage4_final_5seed_results.json", pred_dir=PHASE2_DIR / "preds")


def main():
    parser = argparse.ArgumentParser(description="论文全流程统一入口（按第 1–5 章顺序组织）")
    parser.add_argument("--summary", action="store_true", help="按论文顺序打印全部定量汇总表")
    parser.add_argument("--train", action="store_true", help="完整重跑第 1–5 章全部训练实验")
    parser.add_argument("--figures", action="store_true", help="重新生成全部 9 幅论文矢量 PDF 插图")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--seeds", type=int, nargs="+", default=FIVE_SEEDS)
    args = parser.parse_args()

    if not (args.summary or args.train or args.figures):
        args.summary = True

    if args.train:
        run_train_all(horizons=args.horizons, seeds=args.seeds)
    if args.summary:
        run_summary_all()
    if args.figures:
        from plotting.build_all_figures import build_figures
        build_figures()


if __name__ == "__main__":
    main()
