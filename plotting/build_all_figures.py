"""
论文全部矢量图表统一生成入口 (Build All Paper Figures)
=====================================================
严格对应正文图号（图 3 为 TikZ 架构图，由 paper/figures/fig3_specgate_v3_zh_tikz.tex 编译）：
  - 第 1 章：图 1 (fig1_eda_spectral_shift.pdf)、图 2 (fig2_feature_and_evolution.pdf)
  - 第 4 章：图 4 (fig4_ablation_spectral_gate.pdf)、图 5 (fig5_physics_interpretability.pdf)
  - 第 5 章：图 6 (fig6_benchmark_pareto.pdf)、图 7 (fig7_per_channel_heatmap.pdf)、
            图 8 (fig8_loss_convergence.pdf)、图 9 (fig9_ot_predictions.pdf)、
            图 10 (fig10_ot_residual_calibration.pdf)

用法示例：
  python plotting/build_all_figures.py                  # 生成全部 9 幅 Python 矢量 PDF
  python plotting/build_all_figures.py --chapter 1 4    # 仅生成第 1 章与第 4 章图表
  python plotting/build_all_figures.py --figs 2 5 6     # 按正文图号生成指定图表
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plotting.ch1_figures import make_fig1, make_fig2
from plotting.ch4_figures import make_fig4, make_fig5
from plotting.ch5_figures import make_fig6, make_fig7, make_fig8, make_fig9, make_fig10

FIGURE_REGISTRY = {
    1: (1, "fig1_eda_spectral_shift.pdf", make_fig1),
    2: (1, "fig2_feature_and_evolution.pdf", make_fig2),
    4: (4, "fig4_ablation_spectral_gate.pdf", make_fig4),
    5: (4, "fig5_physics_interpretability.pdf", make_fig5),
    6: (5, "fig6_benchmark_pareto.pdf", make_fig6),
    7: (5, "fig7_per_channel_heatmap.pdf", make_fig7),
    8: (5, "fig8_loss_convergence.pdf", make_fig8),
    9: (5, "fig9_ot_predictions.pdf", make_fig9),
    10: (5, "fig10_ot_residual_calibration.pdf", make_fig10),
}


def build_figures(chapters=None, fig_ids=None):
    selected = []
    for fid, (ch, fname, fn) in FIGURE_REGISTRY.items():
        if fig_ids and fid not in fig_ids:
            continue
        if chapters and ch not in chapters:
            continue
        selected.append((fid, ch, fname, fn))

    print(f"Generating {len(selected)} publication-grade PDF figure(s)...", flush=True)
    for fid, ch, fname, fn in selected:
        print(f"  [Ch.{ch} | Fig.{fid:>2d}] -> {fname}", flush=True)
        fn()
    print("All requested figures generated successfully.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="按论文章节/图号统一生成出版级矢量插图")
    parser.add_argument("--chapter", type=int, nargs="+", choices=[1, 4, 5], help="按章节筛选")
    parser.add_argument("--figs", type=int, nargs="+", choices=list(FIGURE_REGISTRY.keys()), help="按正文图号筛选")
    args = parser.parse_args()
    build_figures(chapters=args.chapter, fig_ids=args.figs)


if __name__ == "__main__":
    main()
