"""
论文第 4 章插图（图 4 与图 5）
==============================
注：图 3 (fig3_specgate_v3_zh_tikz.pdf) 为自定义 TikZ 架构图，由 paper/figures/fig3_specgate_v3_zh_tikz.tex 编译。
  - 图 4 (fig4_ablation_spectral_gate.pdf)    : 第 4.4 节，组件消融、24h 复数耦合与频带权重占比演化
  - 图 5 (fig5_physics_interpretability.pdf)  : 第 4.4 节，SpecGate-Net v3 四类内部物理表征可解释性分析
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from plotting.style import (
    COLS,
    P2_DIR,
    PALETTE,
    RES_DIR,
    apply_pub_style,
    pub_heatmap,
    save_pub_fig,
)


def make_fig4():
    """图 4：组件消融与频域门控验证（5 种子消融柱状图 + 24h 耦合矩阵 + 100% 频带占比堆叠面积图）。"""
    apply_pub_style()
    main_res = json.load(open(RES_DIR / "main_results.json", encoding="utf-8"))
    ab_res = json.load(open(RES_DIR / "ablation_results.json", encoding="utf-8"))
    art_336 = np.load(RES_DIR / "artifacts" / "SpecGate-Net_O336_seed42.npz")

    fig = plt.figure(figsize=(13.8, 8.0))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.25)

    variants = [
        (r"SpecGate-v1" + "\n" + r"(基准)", main_res, "SpecGate-Net"),
        (r"去除窗口" + "\n" + r"去均值", ab_res, "w/o_DC_Center"),
        (r"改用标准" + "\n" + r"RevIN", ab_res, "w/_Full_RevIN"),
        (r"去除复数" + "\n" + r"相位混合", ab_res, "w/o_ComplexCD"),
        (r"去除低频" + "\n" + r"通道混合", ab_res, "w/o_LowAC_CD"),
        (r"去除高频" + "\n" + r"降噪门控", ab_res, "w/o_HF_Gate"),
        (r"去除频域" + "\n" + r"辅助损失", ab_res, "w/o_FreqLoss"),
    ]

    for idx, O in enumerate(["96", "336"]):
        ax = fig.add_subplot(gs[0, idx])
        labels = [v[0] for v in variants]
        mses = [v[1][O][v[2]]["test_mse_mean"] for v in variants]
        stds = [v[1][O][v[2]]["test_mse_std"] for v in variants]
        x = np.arange(len(labels))
        bar_colors = [PALETTE["sg_pro_huber"]] + ["#5C6B73"] * (len(labels) - 1)
        bars = ax.bar(x, mses, yerr=stds, capsize=3, color=bar_colors, edgecolor="white", lw=0.5, width=0.56)
        ax.axhline(mses[0], color=PALETTE["sg_pro_huber"], ls="--", lw=1.05, alpha=0.80)
        top_vals = [m + s for m, s in zip(mses, stds)]
        span = max(top_vals) - min(mses) * 0.96
        for bar, val, sd in zip(bars, mses, stds):
            txt = rf"\textbf{{{val:.4f}}}" if val == mses[0] else f"${val:.4f}$"
            ax.text(bar.get_x() + bar.get_width() / 2, val + sd + span * 0.025, txt,
                    ha="center", va="bottom", fontsize=7.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.6, rotation=14, ha="right")
        ax.set_ylabel(r"测试集 7 变量 MSE ($\downarrow$)")
        ax.set_ylim(min(mses) * 0.95, max(top_vals) + span * 0.16)
        tag = "a" if idx == 0 else "b"
        ax.set_title(rf"({tag}) 5 轮核心机制消融实验对比 ($I=96 \to O={O}\,\mathrm{{h}}$)")
        ax.grid(True, axis="y")
        sns.despine(ax=ax)

    # (c) 24h 基频复数耦合幅值矩阵
    ax = fig.add_subplot(gs[1, 0])
    W_off = art_336["W_harm_off_mag"][0]
    pub_heatmap(
        ax, W_off, xlabels=COLS, ylabels=COLS,
        cmap="YlOrRd", fmt="{:.2f}", fontsize=7.8,
        cbar_label=r"耦合幅值 $|W_{\mathrm{off}}|$", cbar_shrink=0.92, cbar_pad=0.03,
    )
    ax.set_xlabel(r"源输入通道 (Source Variable)")
    ax.set_ylabel(r"目标输出通道 (Target Variable)")
    ax.set_title(r"(c) SpecGate-v1 学到的 $24\,\mathrm{h}$ 基频复数耦合幅值 $|W_{\mathrm{off}}(k=4)|$")
    ax.tick_params(axis="x", rotation=20)
    ax.tick_params(axis="y", rotation=0)

    # (d) 100% 归一化堆叠面积图
    ax = fig.add_subplot(gs[1, 1])
    t = np.arange(1, 337)
    g_low = art_336["g_low"][:, -1]
    g_mid = art_336["g_mid"][:, -1]
    g_high = art_336["g_high"][:, -1]
    g_tot = g_low + g_mid + g_high
    p_low = 100.0 * g_low / g_tot
    p_mid = 100.0 * g_mid / g_tot
    p_high = 100.0 * g_high / g_tot

    ax.stackplot(
        t, p_low, p_mid, p_high,
        labels=[
            r"低频趋势占比 $g_{\mathrm{low}}$",
            r"昼夜周期占比 $g_{\mathrm{mid}}$",
            r"高频残差占比 $g_{\mathrm{high}}$",
        ],
        colors=["#4E79A7", "#59A14F", "#F28E2B"],
        alpha=0.84,
        edgecolor="white",
        linewidth=0.9,
    )
    for x_m, lbl_m in [(96, r"第 4 天 ($96\,\mathrm{h}$)"), (168, r"第 7 天 ($168\,\mathrm{h}$)")]:
        ax.axvline(x_m, color="white", ls="--", lw=1.0, alpha=0.85)
        ax.text(x_m + 3, 95.5, lbl_m, fontsize=7.2, color="#222222", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.78))

    ax.text(14, p_low[13] * 0.50, rf"${p_low[0]:.0f}\%$", ha="center", va="center", fontsize=7.8, color="white")
    ax.text(14, p_low[13] + p_mid[13] * 0.50, rf"${p_mid[0]:.0f}\%$", ha="center", va="center", fontsize=7.8, color="white")
    ax.text(14, p_low[13] + p_mid[13] + p_high[13] * 0.50, rf"${p_high[0]:.0f}\%$", ha="center", va="center", fontsize=7.8, color="white")

    ax.text(285, p_low[284] * 0.50, rf"${p_low[-1]:.1f}\%$", ha="center", va="center", fontsize=8.2, color="white")
    ax.text(285, p_low[284] + p_mid[284] * 0.50, rf"${p_mid[-1]:.1f}\%$", ha="center", va="center", fontsize=8.2, color="white")
    ax.annotate(
        rf"高频衰减至 ${p_high[-1]:.1f}\%$",
        xy=(320, 99.4), xytext=(228, 86.5),
        fontsize=7.6, color="#7A3E00",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#F28E2B", lw=0.8, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#B35C00", lw=1.0),
    )

    ax.set_xlim(1, 336)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 48, 96, 168, 240, 336])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(r"未来预测步长 $t$ (小时)")
    ax.set_ylabel(r"通道 OT 各频带相对权重占比 (\%)")
    ax.set_title(r"(d) SpecGate-v1 长程预测 ($O=336\,\mathrm{h}$) 频带权重占比演化")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3,
              frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.2)
    sns.despine(ax=ax)

    save_pub_fig(fig, "fig4_ablation_spectral_gate")


def make_fig5():
    """图 5：主模型 SpecGate-Net v3 (O=336h) 内部参数物理可解释性分析（2x2 网格）。"""
    apply_pub_style()
    pro = np.load(P2_DIR / "artifacts" / "SpecGate-Pro_O336_seed42.npz")
    Q24 = pro["Q24"]
    W_mag = pro["W_harm_off_mag"][0]
    g_A = pro["g_A"]
    g_B = pro["g_B"]
    taus = pro["learned_tau"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), gridspec_kw={"hspace": 0.36, "wspace": 0.28})

    # (a) 全局 24h 日周期模板
    ax = axes[0, 0]
    hrs = np.arange(24)
    ch_plot = [
        (0, "HUFL (高有用负荷)", PALETTE["train"], "-", "o"),
        (1, "HULL (高无用负荷)", PALETTE["patchtst"], "--", "s"),
        (4, "LUFL (低有用负荷)", PALETTE["pos"], "-.", "^"),
        (6, "OT (变压器油温)", PALETTE["sg_pro_huber"], "-", "*"),
    ]
    for c_idx, lbl, col, ls, mk in ch_plot:
        lw = 2.3 if c_idx == 6 else 1.55
        ms = 6.0 if c_idx == 6 else 3.8
        ax.plot(hrs, Q24[:, c_idx], color=col, ls=ls, lw=lw, marker=mk, ms=ms, markevery=2, label=lbl)
    ax.axvline(0, color=PALETTE["train"], ls=":", lw=1.05, alpha=0.75)
    ax.axvline(14, color=PALETTE["sg_pro_huber"], ls=":", lw=1.05, alpha=0.75)
    ax.annotate("", xy=(14, 0.21), xytext=(0, 0.21),
                arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.15))
    ax.text(7.0, 0.22, r"热惯性峰滞后 $\approx 14\,\mathrm{h}$", ha="center", va="bottom", fontsize=8.0, color="#222222")
    ax.axhline(0, color="#7F8C8D", lw=0.7, alpha=0.55)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.set_xlim(-0.6, 23.6)
    ax.set_ylim(-0.24, 0.275)
    ax.set_xlabel(r"日内小时时刻 $h \in \{0,\dots,23\}$")
    ax.set_ylabel(r"标准化日周期模板 $Q_{24}[h, c]$")
    ax.set_title(r"(a) SpecGate-v3 学得的全局 $24\,\mathrm{h}$ 日周期模板 $Q_{24}$")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.4)
    ax.grid(True)
    sns.despine(ax=ax)

    # (b) 24h 复数耦合幅值矩阵
    ax = axes[0, 1]
    pub_heatmap(
        ax, W_mag, xlabels=COLS, ylabels=COLS,
        cmap="YlOrRd", fmt="{:.2f}", fontsize=7.8,
        cbar_label=r"复数耦合幅值 $|W_{\mathrm{off}}|$", cbar_shrink=0.92, cbar_pad=0.03,
    )
    ax.add_patch(plt.Rectangle((6, 0), 1, 6, fill=False, edgecolor=PALETTE["sg_pro_huber"], lw=1.9))
    ax.set_xlabel(r"目标通道 (Target) | 末列 $\mathrm{Load}\to\mathrm{OT}$")
    ax.set_ylabel(r"源通道 (Source)")
    ax.set_title(r"(b) SpecGate-v3 $24\,\mathrm{h}$ 复数耦合幅值（$\mathrm{HUFL}\to\mathrm{OT}$ 相移 $15.3\,\mathrm{h}$）")
    ax.tick_params(axis="x", rotation=18)
    ax.tick_params(axis="y", rotation=0)

    # (c) 7 通道双流平均门控权重分组柱状图
    ax = axes[1, 0]
    x = np.arange(len(COLS))
    w = 0.36
    mean_A = g_A.mean(axis=0)
    mean_B = g_B.mean(axis=0)
    b_a = ax.bar(x - w / 2, mean_A, width=w, color=PALETTE["train"], edgecolor="white", lw=0.5,
                 label=r"支路 A：热容 SSM 主干 ($\bar{g}_A$)")
    b_b = ax.bar(x + w / 2, mean_B, width=w, color=PALETTE["pos"], edgecolor="white", lw=0.5,
                 label=r"支路 B：段级非线性残差 ($\bar{g}_B$)")
    ax.axhline(1.0, color="#7F8C8D", ls="--", lw=0.9, alpha=0.75)

    for bar, val in zip(b_a, mean_A):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"${val:.2f}$",
                ha="center", va="bottom", fontsize=7.2, color="#1E3050", zorder=6,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82))
    for bar, val in zip(b_b, mean_B):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"${val:.2f}$",
                ha="center", va="bottom", fontsize=7.2, color="#005B4D", zorder=6,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82))

    ax.set_xticks(x)
    ax.set_xticklabels(COLS, fontsize=8.4)
    ax.set_ylim(0.65, 1.24)
    ax.set_xlabel(r"ETTh1 物理变量通道")
    ax.set_ylabel(r"长程平均门控权重 ($\bar{g}_A,\ \bar{g}_B$)")
    ax.set_title(r"(c) 7 个物理通道的双流平均门控权重对比（$O=336\,\mathrm{h}$）")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.6)
    ax.grid(True, axis="y")
    sns.despine(ax=ax)

    # (d) 16 组热容时间常数棒棒糖谱图
    ax = axes[1, 1]
    m_idx = np.arange(1, len(taus) + 1)
    ax.axvspan(0.5, 5.5, color="#F28E2B", alpha=0.10)
    ax.axvspan(5.5, 11.5, color="#00A087", alpha=0.10)
    ax.axvspan(11.5, 16.5, color="#3C5488", alpha=0.10)
    ax.axvline(5.5, color="#AAAAAA", ls=":", lw=0.85)
    ax.axvline(11.5, color="#AAAAAA", ls=":", lw=0.85)

    stem_colors = [
        "#E69F00" if tv < 6.0 else ("#00A087" if tv <= 24.0 else "#3C5488")
        for tv in taus
    ]
    for mi, tv, col in zip(m_idx, taus, stem_colors):
        ax.vlines(mi, 0.0, tv, color=col, lw=2.2, alpha=0.88)
        ax.scatter([mi], [tv], color=col, s=46, edgecolor="white", lw=0.6, zorder=5)

    for mi in [1, 5, 8, 11, 14, 16]:
        tv = taus[mi - 1]
        ax.text(mi, tv + 2.2, rf"${tv:.1f}\,\mathrm{{h}}$", ha="center", va="bottom", fontsize=7.3, color="#222222")

    ax.text(3.0, 74.5, r"短时冲击" + "\n" + r"($<6\,\mathrm{h}$)", ha="center", va="top", fontsize=7.6, color="#9A5B00")
    ax.text(8.5, 74.5, r"昼夜热容" + "\n" + r"($6\text{--}24\,\mathrm{h}$)", ha="center", va="top", fontsize=7.6, color="#006655")
    ax.text(14.0, 74.5, r"多日演变" + "\n" + r"($>24\,\mathrm{h}$)", ha="center", va="top", fontsize=7.6, color="#1E3050")

    ax.set_xlim(0.4, 16.6)
    ax.set_ylim(0, 81)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_xlabel(r"热容状态空间模式序号 $m \in \{1,\dots,16\}$")
    ax.set_ylabel(r"学得热时间常数 $\tau_m$ (小时)")
    ax.set_title(r"(d) SpecGate-v3 16 组热容时间常数分布与多尺度热响应分区")
    ax.grid(True, axis="y")
    sns.despine(ax=ax)

    save_pub_fig(fig, "fig5_physics_interpretability")
