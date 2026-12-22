"""
论文第 5 章插图（图 6 至图 10）
===============================
  - 图 6  (fig6_benchmark_pareto.pdf)         : 第 5.1 节，代表模型与公开基线综合对比、步长误差与帕累托前沿
  - 图 7  (fig7_per_channel_heatmap.pdf)      : 第 5.2 节，7 通道 5 种子测试 MSE 热力图
  - 图 8  (fig8_loss_convergence.pdf)         : 第 5.2 节，7 类代表模型训练损失与验证 MSE 收敛曲线
  - 图 9  (fig9_ot_predictions.pdf)           : 第 5.3 节，物理油温预测曲线与末段寒潮局部放大图
  - 图 10 (fig10_ot_residual_calibration.pdf) : 第 5.3 节，全测试集油温残差 KDE 与二维密度校准图
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from scipy.stats import gaussian_kde

from plotting.style import (
    COLS,
    DATA_ROOT,
    P2_DIR,
    PALETTE,
    RES_DIR,
    apply_pub_style,
    pub_heatmap,
    save_pub_fig,
)


def make_fig6():
    """图 6：代表模型与公开基线的综合对比、逐预测步长误差累积及帕累托前沿。"""
    apply_pub_style()
    p1 = json.load(open(RES_DIR / "main_results.json", encoding="utf-8"))
    p2 = json.load(open(P2_DIR / "stage4_final_5seed_results.json", encoding="utf-8"))

    bar_models = [
        ("LSTM-v1", p1, "LSTM"),
        ("LSTM-v3", p2, "LSTM-v3_SegDecomp"),
        ("Trans-v1", p1, "Transformer"),
        ("Trans-v3", p2, "Trans-v3_DualAxis"),
        ("DLinear", p1, "DLinear"),
        ("PatchTST", p1, "PatchTST"),
        ("iTrans", p1, "iTransformer"),
        ("CycleNet", p2, "CycleNet_MLP"),
        ("WaveKAN", p2, "WaveKAN-Mix"),
        ("SpecGate-v1", p1, "SpecGate-Net"),
        ("SpecGate-v3(L)", p2, "SpecGate-Pro(Lite)"),
        ("SpecGate-v3", p2, "SpecGate-Pro(Huber)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.4), gridspec_kw={"hspace": 0.40, "wspace": 0.23})

    # (a) 12 个代表模型 5 轮平均 MSE 总览
    ax = axes[0, 0]
    x = np.arange(len(bar_models))
    w = 0.37
    m96 = [src["96"][k]["test_mse_mean"] for _, src, k in bar_models]
    s96 = [src["96"][k]["test_mse_std"] for _, src, k in bar_models]
    m336 = [src["336"][k]["test_mse_mean"] for _, src, k in bar_models]
    s336 = [src["336"][k]["test_mse_std"] for _, src, k in bar_models]

    ax.bar(x - w / 2, m96, width=w, yerr=s96, capsize=2, color=PALETTE["train"], edgecolor="white", lw=0.4, label=r"$O=96\,\mathrm{h}$")
    ax.bar(x + w / 2, m336, width=w, yerr=s336, capsize=2, color=PALETTE["sg_pro_huber"], edgecolor="white", lw=0.4, label=r"$O=336\,\mathrm{h}$")
    ax.axhline(m336[-1], color=PALETTE["sg_pro_huber"], ls="--", lw=0.9, alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _, _ in bar_models], rotation=28, ha="right", fontsize=8.0)
    ax.set_ylabel(r"测试集 7 变量 MSE ($\downarrow$)")
    ax.set_title(r"(a) 代表模型 5 轮平均测试集 MSE 总览")
    ax.set_ylim(0, 1.56)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax.grid(True, axis="y")
    sns.despine(ax=ax)

    # (b) 长程 O=336 精细对比
    ax = axes[0, 1]
    modern = [m for m in bar_models if m[0] not in ("LSTM-v1", "Trans-v1")]
    xm = np.arange(len(modern))
    mm_mse = [src["336"][k]["test_mse_mean"] for _, src, k in modern]
    mm_mses = [src["336"][k]["test_mse_std"] for _, src, k in modern]
    mm_mae = [src["336"][k]["test_mae_mean"] for _, src, k in modern]
    mm_maes = [src["336"][k]["test_mae_std"] for _, src, k in modern]

    b1 = ax.bar(xm - w / 2, mm_mse, width=w, yerr=mm_mses, capsize=2.2, color=PALETTE["sg_pro_huber"], edgecolor="white", lw=0.4, label=r"$O=336$ MSE")
    ax.bar(xm + w / 2, mm_mae, width=w, yerr=mm_maes, capsize=2.2, color=PALETTE["pos"], edgecolor="white", lw=0.4, label=r"$O=336$ MAE")
    for bar, val, sd in zip(b1, mm_mse, mm_mses):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.004, f"${val:.3f}$",
                ha="center", va="bottom", fontsize=7.1, rotation=42)
    ax.set_xticks(xm)
    ax.set_xticklabels([n for n, _, _ in modern], rotation=28, ha="right", fontsize=8.0)
    ax.set_ylim(0.41, 0.545)
    ax.set_ylabel(r"长程 $O=336\,\mathrm{h}$ 测试误差 ($\downarrow$)")
    ax.set_title(r"(b) 长程 $O=336\,\mathrm{h}$ 改进模型与公开基线精细对比（5 轮均值 $\pm$ 标准差）")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax.grid(True, axis="y")
    sns.despine(ax=ax)

    # (c) 逐预测步长误差累积曲线 e(t)
    ax = axes[1, 0]
    t = np.arange(1, 337)
    h_lines = [
        ("DLinear", p1["336"]["DLinear"]["horizon_mse_mean"], PALETTE["dlinear"], ":", 1.35),
        ("PatchTST", p1["336"]["PatchTST"]["horizon_mse_mean"], PALETTE["patchtst"], "--", 1.35),
        ("iTransformer", p1["336"]["iTransformer"]["horizon_mse_mean"], PALETTE["itransformer"], "--", 1.35),
        ("CycleNet-MLP", p2["336"]["CycleNet_MLP"]["horizon_mse_mean"], PALETTE["cyclenet"], "--", 1.35),
        ("LSTM-v3", p2["336"]["LSTM-v3_SegDecomp"]["horizon_mse_mean"], PALETTE["lstm_v3"], "-.", 1.55),
        ("Trans-v3", p2["336"]["Trans-v3_DualAxis"]["horizon_mse_mean"], PALETTE["trans_v3"], "-.", 1.55),
        ("SpecGate-v3-Lite", p2["336"]["SpecGate-Pro(Lite)"]["horizon_mse_mean"], PALETTE["sg_pro_lite"], "--", 1.65),
        ("SpecGate-v3", p2["336"]["SpecGate-Pro(Huber)"]["horizon_mse_mean"], PALETTE["sg_pro_huber"], "-", 2.2),
    ]
    for lbl, curve, col, ls, lw in h_lines:
        ax.plot(t, curve, color=col, ls=ls, lw=lw, label=lbl)
    ax.set_title(r"(c) 长程预测 ($O=336\,\mathrm{h}$) 逐预测步长误差累积曲线 $e(t)$")
    ax.set_xlabel(r"未来预测步长 $t$ (小时)")
    ax.set_ylabel(r"步长平均 $\mathrm{MSE}(t)$")
    ax.set_ylim(0.18, 0.64)
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.4)
    ax.grid(True)
    sns.despine(ax=ax)

    # (d) 精度-参数量帕累托前沿
    ax = axes[1, 1]
    pareto_pts = [
        ("SpecGate-v3-Lite", p2, "SpecGate-Pro(Lite)", PALETTE["sg_pro_lite"], "*", 220, (1.16, -0.0052)),
        ("SpecGate-v3", p2, "SpecGate-Pro(Huber)", PALETTE["sg_pro_huber"], "*", 270, (0.36, -0.0082)),
        ("SpecGate-v1", p1, "SpecGate-Net", PALETTE["sg_v1"], "o", 95, (1.13, -0.0044)),
        ("WaveKAN-Mix", p2, "WaveKAN-Mix", PALETTE["wavekan"], "D", 90, (0.36, -0.0072)),
        ("SpecSSM-Net", p2, "SpecSSM-Net", PALETTE["specssm"], "D", 90, (0.34, 0.0046)),
        ("DLinear", p1, "DLinear", PALETTE["dlinear"], "s", 85, (1.15, -0.0018)),
        ("CycleNet", p2, "CycleNet_MLP", PALETTE["cyclenet"], "s", 90, (1.15, -0.0012)),
        ("TimeMixer", p2, "TimeMixer", PALETTE["timemixer"], "s", 90, (1.15, 0.0038)),
        ("iTransformer", p1, "iTransformer", PALETTE["itransformer"], "^", 105, (0.52, -0.0058)),
        ("PatchTST", p1, "PatchTST", PALETTE["patchtst"], "^", 105, (0.43, 0.0042)),
        ("LSTM-v3", p2, "LSTM-v3_SegDecomp", PALETTE["lstm_v3"], "P", 130, (0.39, -0.0068)),
        ("Trans-v3", p2, "Trans-v3_DualAxis", PALETTE["trans_v3"], "P", 130, (0.40, 0.0042)),
    ]
    pf_x = [
        0.5 * (p2["96"]["SpecGate-Pro(Lite)"]["params"] + p2["336"]["SpecGate-Pro(Lite)"]["params"]) / 1000.0,
        0.5 * (p2["96"]["SpecGate-Pro(Huber)"]["params"] + p2["336"]["SpecGate-Pro(Huber)"]["params"]) / 1000.0,
    ]
    pf_y = [
        0.5 * (p2["96"]["SpecGate-Pro(Lite)"]["test_mse_mean"] + p2["336"]["SpecGate-Pro(Lite)"]["test_mse_mean"]),
        0.5 * (p2["96"]["SpecGate-Pro(Huber)"]["test_mse_mean"] + p2["336"]["SpecGate-Pro(Huber)"]["test_mse_mean"]),
    ]
    ax.plot(pf_x, pf_y, ls="--", lw=1.2, color=PALETTE["sg_pro_huber"], alpha=0.65, zorder=3, label=r"帕累托最优前沿")

    for lbl, src, k, col, mk, sz, (fx, dy) in pareto_pts:
        avg_mse = 0.5 * (src["96"][k]["test_mse_mean"] + src["336"][k]["test_mse_mean"])
        pk = 0.5 * (src["96"][k]["params"] + src["336"][k]["params"]) / 1000.0
        ax.scatter(pk, avg_mse, s=sz, color=col, marker=mk, edgecolor="black", lw=0.7, zorder=5)
        is_star = "SpecGate-v3" in lbl
        txt = rf"\textbf{{{lbl}}} ({pk:.0f}K)" if is_star else f"{lbl} ({pk:.0f}K)"
        ax.annotate(txt, xy=(pk, avg_mse), xytext=(pk * fx, avg_mse + dy), fontsize=7.4,
                    color=PALETTE["sg_pro_huber"] if is_star else "#2D3748")

    ax.set_xscale("log")
    ax.set_xlim(14, 2800)
    ax.set_ylim(0.392, 0.452)
    ax.set_xlabel(r"短长程平均参数量 (千参数 K，对数坐标)")
    ax.set_ylabel(r"短长程平均测试 MSE ($\downarrow$)")
    ax.set_title(r"(d) 模型精度与参数规模帕累托前沿对比")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.8)
    ax.grid(True, which="both")
    sns.despine(ax=ax)

    save_pub_fig(fig, "fig6_benchmark_pareto")


def make_fig7():
    """图 7：各改进模型与对比基准在 7 个物理通道及均值上的 5 种子测试 MSE 热力图。"""
    apply_pub_style()
    p2 = json.load(open(P2_DIR / "stage4_final_5seed_results.json", encoding="utf-8"))

    models = [
        ("LSTM-v2", "LSTM-v2_DeepRes"),
        ("LSTM-v3", "LSTM-v3_SegDecomp"),
        ("Trans-v2", "Trans-v2_DeepConv"),
        ("Trans-v3", "Trans-v3_DualAxis"),
        ("TimeMixer", "TimeMixer"),
        ("CycleNet-MLP", "CycleNet_MLP"),
        ("WaveKAN-Mix", "WaveKAN-Mix"),
        ("SpecSSM-Net", "SpecSSM-Net"),
        ("SpecGate-v3-Lite", "SpecGate-Pro(Lite)"),
        ("SpecGate-v3 (MSE)", "SpecGate-Pro(MSE)"),
        ("SpecGate-v3", "SpecGate-Pro(Huber)"),
    ]
    col_labels = COLS + [r"\textbf{Mean}"]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"wspace": 0.14})
    for idx, O in enumerate(["96", "336"]):
        ax = axes[idx]
        mat = np.zeros((len(models), 8), dtype=np.float64)
        for r_i, (_, k) in enumerate(models):
            mat[r_i, :7] = np.array(p2[O][k]["per_ch_mse_mean"], dtype=np.float64)
            mat[r_i, 7] = p2[O][k]["test_mse_mean"]

        vmax = 0.86 if O == "96" else 1.06
        pub_heatmap(
            ax, mat,
            xlabels=col_labels,
            ylabels=[m[0] for m in models] if idx == 0 else [""] * len(models),
            cmap="YlGnBu",
            vmin=0.03,
            vmax=vmax,
            fmt="{:.3f}",
            fontsize=7.6,
            cbar_label=r"通道测试 MSE ($\downarrow$)",
            cbar_shrink=0.88,
            cbar_pad=0.025,
        )
        ax.axvline(7.0, color="#1A1A1A", lw=1.4)
        ax.axhline(8.0, color=PALETTE["sg_pro_huber"], lw=1.3, ls="--")

        tag = "a" if idx == 0 else "b"
        ax.set_title(rf"({tag}) $O={O}\,\mathrm{{h}}$ 逐变量 7 通道测试 MSE 精细拆解（5 种子均值）")
        ax.set_xlabel(r"ETTh1 物理变量通道与 7 变量均值")
        if idx == 1:
            ax.set_ylabel("")
        else:
            ax.set_ylabel(r"改进模型与对比基准")
            ax.tick_params(axis="y", rotation=0)
        ax.tick_params(axis="x", rotation=18)

    save_pub_fig(fig, "fig7_per_channel_heatmap")


def make_fig8():
    """图 8：7 类代表模型在 5 组随机种子下的训练损失与验证集标准 MSE 收敛曲线。"""
    apply_pub_style()
    p1 = json.load(open(RES_DIR / "main_results.json", encoding="utf-8"))
    p2 = json.load(open(P2_DIR / "stage4_final_5seed_results.json", encoding="utf-8"))

    curves_cfg = [
        ("LSTM-v1", p1, "LSTM", PALETTE["lstm_v1"], ":"),
        ("Trans-v1", p1, "Transformer", PALETTE["trans_v1"], "-."),
        ("LSTM-v3", p2, "LSTM-v3_SegDecomp", PALETTE["lstm_v3"], "--"),
        ("Trans-v3", p2, "Trans-v3_DualAxis", PALETTE["trans_v3"], "--"),
        ("SpecGate-v1", p1, "SpecGate-Net", PALETTE["sg_v1"], "-."),
        ("SpecGate-v3-Lite", p2, "SpecGate-Pro(Lite)", PALETTE["sg_pro_lite"], "--"),
        ("SpecGate-v3", p2, "SpecGate-Pro(Huber)", PALETTE["sg_pro_huber"], "-"),
    ]

    def _agg_curve(runs, key):
        max_len = max(len(r[key]) for r in runs)
        mat = np.full((len(runs), max_len), np.nan)
        for i, r in enumerate(runs):
            vals = r[key]
            mat[i, : len(vals)] = vals
        valid = np.sum(~np.isnan(mat), axis=0) >= 2
        if not np.any(valid):
            valid = np.sum(~np.isnan(mat), axis=0) >= 1
        ep = np.arange(1, max_len + 1)[valid]
        mean = np.nanmean(mat[:, valid], axis=0)
        std = np.nanstd(mat[:, valid], axis=0)
        best_ep = int(np.round(np.mean([r["best_epoch"] for r in runs])))
        best_val = float(np.mean([r["best_val_mse"] for r in runs]))
        return ep, mean, std, best_ep, best_val

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.6), gridspec_kw={"hspace": 0.36, "wspace": 0.22})
    for row, O in enumerate(["96", "336"]):
        ax_tr = axes[row, 0]
        ax_va = axes[row, 1]

        for lbl, src, key, col, ls in curves_cfg:
            runs = src[O][key]["runs"]
            lw = 2.1 if lbl == "SpecGate-v3" else 1.45

            ep_t, m_t, s_t, _, _ = _agg_curve(runs, "train_losses")
            ax_tr.plot(ep_t, m_t, color=col, ls=ls, lw=lw, label=lbl)
            ax_tr.fill_between(ep_t, m_t - s_t, m_t + s_t, color=col, alpha=0.12, lw=0)

            ep_v, m_v, s_v, b_ep, b_val = _agg_curve(runs, "val_mses")
            ax_va.plot(ep_v, m_v, color=col, ls=ls, lw=lw, label=lbl)
            ax_va.fill_between(ep_v, m_v - s_v, m_v + s_v, color=col, alpha=0.12, lw=0)
            if lbl in ("SpecGate-v3", "SpecGate-v3-Lite", "LSTM-v1", "Trans-v1"):
                mk = "*" if "SpecGate-v3" in lbl else "o"
                ms = 8.5 if "SpecGate-v3" in lbl else 5.0
                ax_va.scatter([b_ep], [b_val], color=col, marker=mk, s=ms ** 2, edgecolor="black", lw=0.5, zorder=6)

        tag_l = "a" if row == 0 else "c"
        tag_r = "b" if row == 0 else "d"
        ax_tr.set_title(rf"({tag_l}) $O={O}\,\mathrm{{h}}$ 训练损失收敛曲线（5 种子均值 $\pm 1\sigma$）")
        ax_tr.set_xlabel(r"训练轮次 (Epoch)")
        ax_tr.set_ylabel(r"训练目标损失 (Training Loss)")
        ax_tr.set_xlim(1, 20)
        ax_tr.set_xticks([2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
        ax_tr.grid(True)
        sns.despine(ax=ax_tr)

        ax_va.set_title(rf"({tag_r}) $O={O}\,\mathrm{{h}}$ 验证集标准 MSE 演化与早停最优点")
        ax_va.set_xlabel(r"训练轮次 (Epoch)")
        ax_va.set_ylabel(r"验证集 7 变量 MSE ($\downarrow$)")
        ax_va.set_xlim(1, 20)
        ax_va.set_xticks([2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
        ax_va.set_ylim(0.65, 1.24) if O == "96" else ax_va.set_ylim(1.22, 1.72)
        ax_va.grid(True)
        sns.despine(ax=ax_va)

        if row == 0:
            ax_tr.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.5)
            ax_tr.text(0.98, 0.06, r"注：SpecGate-v3 采用双域复合目标，损失量纲低于纯 MSE",
                       transform=ax_tr.transAxes, ha="right", va="bottom", fontsize=7.2, color="#555555",
                       bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#DDDDDD", alpha=0.9))
            ax_va.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.3)

    save_pub_fig(fig, "fig8_loss_convergence")


def make_fig9():
    """图 9：物理量纲下变压器油温 (OT, °C) 预测曲线与真实值对比（含末段寒潮局部放大图）。"""
    apply_pub_style()
    te_df = pd.read_csv(DATA_ROOT / "test_set.csv")
    tr_df = pd.read_csv(DATA_ROOT / "train_set.csv")
    ot_mean = float(tr_df["OT"].mean())
    ot_std = float(tr_df["OT"].std())
    ot_raw_test = te_df["OT"].values.astype(np.float32)

    series_cfg = [
        ("LSTM-v1", RES_DIR / "preds" / "LSTM_O{O}_seed42.npz", PALETTE["lstm_v1"], ":", 1.25),
        ("Trans-v1", RES_DIR / "preds" / "Transformer_O{O}_seed42.npz", PALETTE["trans_v1"], "-.", 1.25),
        ("LSTM-v3", P2_DIR / "preds" / "LSTM-v3_SegDecomp_O{O}_seed42.npz", PALETTE["lstm_v3"], "--", 1.45),
        ("Trans-v3", P2_DIR / "preds" / "Trans-v3_DualAxis_O{O}_seed42.npz", PALETTE["trans_v3"], "--", 1.45),
        ("SpecGate-v3", P2_DIR / "preds" / "SpecGate-Pro(Huber)_O{O}_seed42.npz", PALETTE["sg_pro_huber"], "-", 2.05),
    ]

    win_indices = {96: [360, 1680], 336: [240, 1440]}
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.0), gridspec_kw={"hspace": 0.36, "wspace": 0.20})

    for row, O in enumerate([96, 336]):
        loaded = {}
        gt_all = None
        for lbl, p_tpl, _, _, _ in series_cfg:
            d = np.load(Path(str(p_tpl).format(O=O)))
            loaded[lbl] = d["preds_ot"] * ot_std + ot_mean
            if gt_all is None:
                gt_all = d["trues_ot"] * ot_std + ot_mean

        for col, w_idx in enumerate(win_indices[O]):
            ax = axes[row, col]
            hist_ot = ot_raw_test[w_idx : w_idx + 96]
            ax.plot(np.arange(-96, 0), hist_ot, color=PALETTE["hist"], lw=1.25, alpha=0.80,
                    label=r"历史输入 ($96\,\mathrm{h}$)" if (row == 0 and col == 0) else None)
            ax.axvline(0, color="#222222", ls="--", lw=0.95, alpha=0.70)
            ax.axvspan(-96, 0, color="#EDF2F7", alpha=0.60)

            t_fut = np.arange(0, O)
            gt_win = gt_all[w_idx]

            if np.any(gt_win < 0.0):
                ax.axhline(0.0, color="#4A90E2", ls=":", lw=0.8, alpha=0.65)
                ax.fill_between(t_fut, np.minimum(gt_win, 0.0), 0.0, where=(gt_win < 0.0),
                                color="#90CDF4", alpha=0.22)

            ax.plot(t_fut, gt_win, color=PALETTE["gt"], lw=1.95, label=r"真实油温 Ground Truth", zorder=4)
            for lbl, _, color, ls, lw in series_cfg:
                ax.plot(t_fut, loaded[lbl][w_idx], color=color, ls=ls, lw=lw, alpha=0.92, label=lbl,
                        zorder=5 if "SpecGate-v3" in lbl else 3)

            start_date = str(te_df["date"].iloc[w_idx + 96])[:13]
            tag = chr(ord("a") + row * 2 + col)
            ax.set_title(rf"({tag}) 预测步长 $O={O}\,\mathrm{{h}}$ | 测试窗口起始: {start_date}:00")
            ax.set_xlabel(r"相对预测起始时刻步长 (小时)")
            if col == 0:
                ax.set_ylabel(r"变压器油温 OT ($^\circ\mathrm{C}$)")
            ax.grid(True)
            sns.despine(ax=ax)

            if row == 0 and col == 0:
                ax.set_ylim(4.8, 19.2)
                ax.legend(loc="upper right", fontsize=7.4, ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
            elif row == 1 and col == 0:
                ax.set_ylim(4.5, 22.2)
                ax.legend(loc="upper left", fontsize=7.2, ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

            if row == 1 and col == 1:
                ax.set_ylim(-4.0, 23.8)
                axins = inset_axes(ax, width="46%", height="34%", loc="upper right", borderpad=0.85)
                z0, z1 = 216, 336
                tz = np.arange(z0, z1)
                axins.plot(tz, gt_win[z0:z1], color=PALETTE["gt"], lw=1.6)
                axins.plot(tz, loaded["LSTM-v3"][w_idx, z0:z1], color=PALETTE["lstm_v3"], ls="--", lw=1.2)
                axins.plot(tz, loaded["Trans-v3"][w_idx, z0:z1], color=PALETTE["trans_v3"], ls="--", lw=1.2)
                axins.plot(tz, loaded["SpecGate-v3"][w_idx, z0:z1], color=PALETTE["sg_pro_huber"], lw=1.7)
                axins.set_xlim(z0, z1)
                y_sub = gt_win[z0:z1]
                axins.set_ylim(float(y_sub.min()) - 1.2, float(y_sub.max()) + 2.2)
                axins.set_title(r"末段寒潮局部放大 ($216\text{--}336\,\mathrm{h}$)", fontsize=7.2, pad=2)
                axins.tick_params(labelsize=6.8)
                axins.grid(True, alpha=0.35)
                mark_inset(ax, axins, loc1=3, loc2=4, fc="none", ec="#666666", lw=0.70, ls="--")

    save_pub_fig(fig, "fig9_ot_predictions")


def make_fig10():
    """图 10：全测试集物理油温残差分布 KDE 与 SpecGate-v3 预测-真值二维密度校准图。"""
    apply_pub_style()
    kde_models = [
        ("LSTM-v1", RES_DIR / "preds" / "LSTM_O{O}_seed42.npz", PALETTE["lstm_v1"], ":"),
        ("Trans-v1", RES_DIR / "preds" / "Transformer_O{O}_seed42.npz", PALETTE["trans_v1"], "-."),
        ("LSTM-v3", P2_DIR / "preds" / "LSTM-v3_SegDecomp_O{O}_seed42.npz", PALETTE["lstm_v3"], "--"),
        ("Trans-v3", P2_DIR / "preds" / "Trans-v3_DualAxis_O{O}_seed42.npz", PALETTE["trans_v3"], "--"),
        ("SpecGate-v3", P2_DIR / "preds" / "SpecGate-Pro(Huber)_O{O}_seed42.npz", PALETTE["sg_pro_huber"], "-"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.6), gridspec_kw={"hspace": 0.36, "wspace": 0.24})
    for row, O in enumerate([96, 336]):
        ax_kde = axes[row, 0]
        ax_cal = axes[row, 1]

        pro_y, pro_p = None, None
        for lbl, p_tpl, col, ls in kde_models:
            d = np.load(Path(str(p_tpl).format(O=O)))
            y = (d["trues_ot"] * d["ot_std"] + d["ot_mean"]).ravel()
            p = (d["preds_ot"] * d["ot_std"] + d["ot_mean"]).ravel()
            err = p - y
            stride = max(1, len(err) // 30000)
            lw = 2.2 if lbl == "SpecGate-v3" else 1.45
            fill_flag = (lbl == "SpecGate-v3") or ("v1" in lbl)
            alpha_f = 0.22 if lbl == "SpecGate-v3" else 0.10
            mean_e = float(err.mean())
            kde = gaussian_kde(err[::stride])
            x_grid = np.linspace(-10.0, 20.0, 400)
            y_dens = kde(x_grid)
            ax_kde.plot(x_grid, y_dens, color=col, ls=ls, lw=lw,
                        label=rf"{lbl} ($\mu_e={mean_e:+.2f}^\circ\mathrm{{C}}$)")
            if fill_flag:
                ax_kde.fill_between(x_grid, 0.0, y_dens, color=col, alpha=alpha_f, lw=0)
            if lbl == "SpecGate-v3":
                pro_y, pro_p = y, p

        ax_kde.axvline(0.0, color="#1A1A1A", ls="--", lw=1.0)
        ax_kde.set_xlim(-9.5, 19.5)
        tag_l = "a" if row == 0 else "c"
        ax_kde.set_title(rf"({tag_l}) $O={O}\,\mathrm{{h}}$ 测试集油温物理残差分布 KDE ($e=\hat{{y}}-y$)")
        ax_kde.set_xlabel(r"预测物理残差 $e = \hat{y}_{\mathrm{OT}} - y_{\mathrm{OT}}$ ($^\circ\mathrm{C}$)")
        ax_kde.set_ylabel(r"概率密度 (KDE)")
        ax_kde.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.6)
        ax_kde.grid(True)
        sns.despine(ax=ax_kde)

        hb = ax_cal.hexbin(pro_y, pro_p, gridsize=48, cmap="PuBu", mincnt=1, bins="log", linewidths=0.1)
        lo, hi = -4.5, 15.5
        ax_cal.plot([lo, hi], [lo, hi], color=PALETTE["sg_pro_huber"], ls="--", lw=1.5, label=r"理想校准线 $\hat{y}=y$")
        ax_cal.plot([lo, hi], [lo + 2.0, hi + 2.0], color="#7F8C8D", ls=":", lw=0.95, label=r"$\pm 2^\circ\mathrm{C}$ 误差包络带")
        ax_cal.plot([lo, hi], [lo - 2.0, hi - 2.0], color="#7F8C8D", ls=":", lw=0.95)
        ax_cal.set_xlim(lo, hi)
        ax_cal.set_ylim(lo, hi)

        mae_v = float(np.mean(np.abs(pro_p - pro_y)))
        bias_v = float(np.mean(pro_p - pro_y))
        r_v = float(np.corrcoef(pro_y, pro_p)[0, 1])
        ax_cal.text(
            0.04, 0.94,
            rf"$\mathrm{{MAE}} = {mae_v:.2f}^\circ\mathrm{{C}}$" + "\n"
            + rf"$\mathrm{{Bias}} = {bias_v:+.2f}^\circ\mathrm{{C}}$" + "\n"
            + rf"$\mathrm{{Pearson}}\ r = {r_v:.3f}$",
            transform=ax_cal.transAxes,
            va="top", ha="left", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )
        cb = fig.colorbar(hb, ax=ax_cal, pad=0.02, shrink=0.92)
        cb.set_label(r"样本点数（对数色标）", fontsize=8.0)

        tag_r = "b" if row == 0 else "d"
        ax_cal.set_title(rf"({tag_r}) $O={O}\,\mathrm{{h}}$ SpecGate-v3 预测-真值密度校准图")
        ax_cal.set_xlabel(r"真实变压器油温 $y_{\mathrm{OT}}$ ($^\circ\mathrm{C}$)")
        ax_cal.set_ylabel(r"预测变压器油温 $\hat{y}_{\mathrm{OT}}$ ($^\circ\mathrm{C}$)")
        ax_cal.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.8)
        ax_cal.grid(True)
        sns.despine(ax=ax_cal)

    save_pub_fig(fig, "fig10_ot_residual_calibration")
