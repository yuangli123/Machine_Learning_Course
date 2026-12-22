"""
论文第 1 章插图（图 1 与图 2）
==============================
  - 图 1 (fig1_eda_spectral_shift.pdf)    : 第 1.3 节，ETTh1 跨季节分布与分频带相关性诊断
  - 图 2 (fig2_feature_and_evolution.pdf) : 第 1.4 节，特征筛选误差变化与三类方法断轴演进对比
"""

import json

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plotting.style import (
    COLS,
    DATA_ROOT,
    P2_DIR,
    PALETTE,
    RES_DIR,
    apply_pub_style,
    band_filter,
    save_pub_fig,
)


def make_fig1():
    """图 1：ETTh1 跨季节分布与分频带相关性诊断。"""
    apply_pub_style()
    tr = pd.read_csv(DATA_ROOT / "train_set.csv")
    va = pd.read_csv(DATA_ROOT / "validation_set.csv")
    te = pd.read_csv(DATA_ROOT / "test_set.csv")

    fig = plt.figure(figsize=(13.6, 8.2))
    gs_top = fig.add_gridspec(1, 3, left=0.06, right=0.98, top=0.94, bottom=0.55,
                              width_ratios=[1.85, 0.45, 1.05], wspace=0.22)
    gs_bot = fig.add_gridspec(1, 3, left=0.06, right=0.98, top=0.43, bottom=0.08, wspace=0.26)

    # (a) 全时段 OT 轨迹
    ax_ts = fig.add_subplot(gs_top[0, 0])
    va_c = va.iloc[96:].reset_index(drop=True)
    te_c = te.iloc[96:].reset_index(drop=True)
    n_tr, n_va, n_te = len(tr), len(va_c), len(te_c)
    t_tr = np.arange(n_tr)
    t_va = np.arange(n_tr, n_tr + n_va)
    t_te = np.arange(n_tr + n_va, n_tr + n_va + n_te)

    ax_ts.plot(t_tr, tr["OT"].values, color=PALETTE["train"], lw=0.65, alpha=0.92,
               label=r"训练集 ($\mu=17.13^\circ\mathrm{C},\ \sigma=9.18$)")
    ax_ts.plot(t_va, va_c["OT"].values, color=PALETTE["val"], lw=0.65, alpha=0.92,
               label=r"验证集 ($\mu=15.72^\circ\mathrm{C},\ \sigma=4.97$)")
    ax_ts.plot(t_te, te_c["OT"].values, color=PALETTE["test"], lw=0.65, alpha=0.92,
               label=r"测试集 ($\mu=5.03^\circ\mathrm{C},\ \sigma=3.26$)")
    ax_ts.axhline(tr["OT"].mean(), xmin=0, xmax=n_tr / (n_tr + n_va + n_te), color=PALETTE["train"], ls="--", lw=1.1)
    ax_ts.axhline(te_c["OT"].mean(), xmin=(n_tr + n_va) / (n_tr + n_va + n_te), xmax=1.0, color=PALETTE["test"], ls="--", lw=1.1)
    ax_ts.axvline(n_tr, color="#7F8C8D", ls=":", lw=1.0)
    ax_ts.axvline(n_tr + n_va, color="#7F8C8D", ls=":", lw=1.0)
    ax_ts.set_ylim(-7, 49)
    ax_ts.set_title(r"(a) ETTh1 变压器油温 (OT) 全时段轨迹与跨季节漂移")
    ax_ts.set_xlabel(r"时间步长 (小时)")
    ax_ts.set_ylabel(r"变压器油温 OT ($^\circ\mathrm{C}$)")
    ax_ts.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.8)
    ax_ts.grid(True)
    sns.despine(ax=ax_ts)

    # (a') 边际核密度分布
    ax_kde = fig.add_subplot(gs_top[0, 1], sharey=ax_ts)
    sns.kdeplot(y=tr["OT"].values, ax=ax_kde, color=PALETTE["train"], fill=True, alpha=0.25, lw=1.4)
    sns.kdeplot(y=va_c["OT"].values, ax=ax_kde, color=PALETTE["val"], fill=True, alpha=0.25, lw=1.4)
    sns.kdeplot(y=te_c["OT"].values, ax=ax_kde, color=PALETTE["test"], fill=True, alpha=0.30, lw=1.4)
    ax_kde.set_xlabel(r"核密度")
    ax_kde.set_ylabel("")
    ax_kde.tick_params(labelleft=False)
    ax_kde.set_title(r"分布核密度")
    ax_kde.grid(True)
    sns.despine(ax=ax_kde)

    # (b) 昼夜带滞后互相关
    ax_lag = fig.add_subplot(gs_top[0, 2])
    lags = np.arange(0, 25)
    for lbl, df, col, ls in [
        (r"Train ($\mathrm{HUFL}\to\mathrm{OT}$)", tr, PALETTE["train"], "-"),
        (r"Val ($\mathrm{HUFL}\to\mathrm{OT}$)", va, PALETTE["val"], "--"),
        (r"Test ($\mathrm{HUFL}\to\mathrm{OT}$)", te, PALETTE["test"], "-."),
    ]:
        D = band_filter(df, 10, 36)
        hufl, ot = D[:, 0], D[:, -1]
        corrs = [np.corrcoef(hufl[:-l], ot[l:])[0, 1] if l > 0 else np.corrcoef(hufl, ot)[0, 1] for l in lags]
        ax_lag.plot(lags, corrs, color=col, ls=ls, lw=1.8, label=lbl)
    ax_lag.axhline(0, color="#333333", lw=0.7, alpha=0.6)
    ax_lag.axvspan(13, 18, color=PALETTE["pos"], alpha=0.14, label=r"热惯性相移峰区")
    ax_lag.set_title(r"(b) 昼夜带 ($10\text{--}36\,\mathrm{h}$) 跨季节热惯性滞后相关")
    ax_lag.set_xlabel(r"滞后步长 $\tau$ (小时)")
    ax_lag.set_ylabel(r"互相关系数 $r(\mathrm{HUFL}_t,\ \mathrm{OT}_{t+\tau})$")
    ax_lag.set_xticks([0, 6, 12, 18, 24])
    ax_lag.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.6)
    ax_lag.grid(True)
    sns.despine(ax=ax_lag)

    # (c)-(e) 三频带相关系数对比
    bands = [
        (r"(c) 低频趋势带 ($P > 48\,\mathrm{h}$)" + "\n" + r"平均漂移 $|\Delta r|=0.407$（剧烈符号翻转）", (48, 1e9)),
        (r"(d) 昼夜周期带 ($10\text{--}36\,\mathrm{h}$)" + "\n" + r"油温耦合漂移 $|\Delta r|\le 0.013$（高度不变）", (10, 36)),
        (r"(e) 高频波动带 ($P < 10\,\mathrm{h}$)" + "\n" + r"油体物理低通阻尼（$|r| < 0.06$）", (0, 10)),
    ]
    loads = COLS[:-1]
    x_pos = np.arange(len(loads))
    w = 0.36
    for idx, (title, (lo, hi)) in enumerate(bands):
        ax = fig.add_subplot(gs_bot[0, idx])
        c_tr = np.corrcoef(band_filter(tr, lo, hi).T)[:-1, -1]
        c_te = np.corrcoef(band_filter(te, lo, hi).T)[:-1, -1]
        ax.bar(x_pos - w / 2, c_tr, width=w, color=PALETTE["train"], edgecolor="white", lw=0.5, label="Train")
        ax.bar(x_pos + w / 2, c_te, width=w, color=PALETTE["test"], edgecolor="white", lw=0.5, label="Test")
        ax.axhline(0, color="#222222", lw=0.8)
        ax.set_ylim(-0.82, 0.85)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(loads, rotation=18)
        ax.set_title(title)
        if idx == 0:
            ax.set_ylabel(r"各负荷与油温 OT 相关系数 $r$")
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=8.0)
        ax.grid(True, axis="y")
        sns.despine(ax=ax)

    save_pub_fig(fig, "fig1_eda_spectral_shift")


def make_fig2():
    """图 2：控制变量特征筛选与三类方法各阶段改进的长程误差断轴对比。"""
    apply_pub_style()
    fs = json.load(open(RES_DIR / "stage1_feature_selection.json", encoding="utf-8"))
    p1 = json.load(open(RES_DIR / "main_results.json", encoding="utf-8"))
    p2 = json.load(open(P2_DIR / "stage4_final_5seed_results.json", encoding="utf-8"))
    s3 = json.load(open(P2_DIR / "stage3_original_explore_results.json", encoding="utf-8"))

    fig = plt.figure(figsize=(14.0, 5.45))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.12], wspace=0.22)
    ax1 = fig.add_subplot(outer[0])

    items = [
        ("F1_+Global24h_Cycle", r"Global $24\,\mathrm{h}$ 原型（入选）"),
        ("F3_+Cal_HoD", r"HourOfDay 谐波（入选）"),
        ("F7_+LoadDiff", r"共线负荷差分（入选）"),
        ("F2_+Global168h_Cycle", r"$168\,\mathrm{h}$ 周原型（淘汰）"),
        ("F4_+Cal_HoD_DoW", r"HoD + 周几（淘汰）"),
        ("F5_+Cal_Month(Neg)", r"月份 Month（反例淘汰）"),
        ("F6_+ApparentPower", r"视在功率 $S$（淘汰）"),
        ("F8_+ThermalEMA", r"热惯性 EMA（淘汰）"),
        ("F9_+CausalDyn", r"$24\,\mathrm{h}$ 差分与波动率（淘汰）"),
    ]
    b96 = fs["96"]["F0_Raw7_Only"]["test_mse"]
    b336 = fs["336"]["F0_Raw7_Only"]["test_mse"]
    y_pos = np.arange(len(items))
    d96 = [fs["96"][k]["test_mse"] - b96 for k, _ in items]
    d336 = [fs["336"][k]["test_mse"] - b336 for k, _ in items]

    h = 0.35
    ax1.axhspan(-0.5, 2.5, color=PALETTE["pos"], alpha=0.07)
    ax1.barh(y_pos - h / 2, d96, height=h, color=[PALETTE["pos"] if v < 0 else PALETTE["neg"] for v in d96],
             edgecolor="white", lw=0.5, alpha=0.88, label=r"$O=96\,\mathrm{h}\ \Delta\mathrm{MSE}$")
    ax1.barh(y_pos + h / 2, d336, height=h, color=[PALETTE["train"] if v < 0 else "#E69F00" for v in d336],
             edgecolor="white", lw=0.5, alpha=0.90, label=r"$O=336\,\mathrm{h}\ \Delta\mathrm{MSE}$")
    ax1.axvline(0.0, color="#222222", lw=0.9)
    ax1.axhline(2.5, color="#7F8C8D", ls="--", lw=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in items], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.0365, 0.0155)
    ax1.set_xlabel(r"相对纯 7 维基线 (F0) 的测试集 $\Delta\mathrm{MSE}$（负值表示精度提升）")
    ax1.set_title(r"(a) 控制变量特征筛选：候选特征相对 F0 的误差变化")
    for idx, v336 in enumerate(d336):
        off = -0.0008 if v336 < 0 else 0.0007
        ha = "right" if v336 < 0 else "left"
        ax1.text(v336 + off, idx + h / 2, f"${v336:+.4f}$", va="center", ha=ha, fontsize=7.6)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax1.grid(True, axis="x")
    sns.despine(ax=ax1)

    # (b) 断轴分组演进柱状图
    right_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1], height_ratios=[1.05, 2.75], hspace=0.08
    )
    ax_top = fig.add_subplot(right_gs[0])
    ax_bot = fig.add_subplot(right_gs[1], sharex=ax_top)

    bar_specs = [
        (0.00, "v1", p1["336"]["LSTM"]["test_mse_mean"], p1["336"]["LSTM"]["test_mse_std"], "#9AB7D3", False),
        (0.72, "v2", p2["336"]["LSTM-v2_DeepRes"]["test_mse_mean"], p2["336"]["LSTM-v2_DeepRes"]["test_mse_std"], "#4F81B5", False),
        (1.44, "v3", p2["336"]["LSTM-v3_SegDecomp"]["test_mse_mean"], p2["336"]["LSTM-v3_SegDecomp"]["test_mse_std"], "#1E4E79", False),
        (2.68, "v1", p1["336"]["Transformer"]["test_mse_mean"], p1["336"]["Transformer"]["test_mse_std"], "#F3B787", False),
        (3.40, "v2", p2["336"]["Trans-v2_DeepConv"]["test_mse_mean"], p2["336"]["Trans-v2_DeepConv"]["test_mse_std"], "#E07A38", False),
        (4.12, "v3", p2["336"]["Trans-v3_DualAxis"]["test_mse_mean"], p2["336"]["Trans-v3_DualAxis"]["test_mse_std"], "#B54A14", False),
        (5.36, "v1", p1["336"]["SpecGate-Net"]["test_mse_mean"], p1["336"]["SpecGate-Net"]["test_mse_std"], "#E7A3AD", False),
        (6.08, "v2", s3["336"]["SpecGate-v2(+G24)"]["test_mse_mean"], 0.0, "#D56777", False),
        (6.80, "v3-L", p2["336"]["SpecGate-Pro(Lite)"]["test_mse_mean"], p2["336"]["SpecGate-Pro(Lite)"]["test_mse_std"], "#BE3A52", False),
        (7.52, "v3", p2["336"]["SpecGate-Pro(Huber)"]["test_mse_mean"], p2["336"]["SpecGate-Pro(Huber)"]["test_mse_std"], "#8F1630", True),
    ]

    xs = [b[0] for b in bar_specs]
    labels = [b[1] for b in bar_specs]
    bw = 0.56

    for ax_sub in (ax_top, ax_bot):
        for x0, _, val, sd, col, is_best in bar_specs:
            ec = "#1A1A1A" if is_best else "white"
            elw = 1.05 if is_best else 0.6
            ax_sub.bar(
                x0, val, width=bw, color=col, edgecolor=ec, linewidth=elw, zorder=3,
                yerr=(sd if sd > 0 else None),
                capsize=2.1,
                error_kw={"elinewidth": 0.9, "ecolor": "#2D3748", "capthick": 0.9, "zorder": 4},
            )
        ax_sub.axvline(2.06, color="#D0D5DD", ls=":", lw=1.0, zorder=1)
        ax_sub.axvline(4.74, color="#D0D5DD", ls=":", lw=1.0, zorder=1)
        ax_sub.grid(True, axis="y", zorder=0)

    ax_top.set_ylim(0.80, 1.58)
    ax_top.set_yticks([0.9, 1.2, 1.5])
    ax_bot.set_ylim(0.425, 0.495)
    ax_bot.set_yticks([0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49])
    ax_top.set_xlim(-0.55, 8.15)

    it_mse = p1["336"]["iTransformer"]["test_mse_mean"]
    cy_mse = p2["336"]["CycleNet_MLP"]["test_mse_mean"]
    ax_bot.axhline(cy_mse, color=PALETTE["cyclenet"], ls=":", lw=1.2, zorder=2)
    ax_bot.axhline(it_mse, color=PALETTE["itransformer"], ls="--", lw=1.2, zorder=2)
    ax_bot.text(8.02, cy_mse + 0.0014, rf"CycleNet-MLP ({cy_mse:.4f})",
                ha="right", va="bottom", fontsize=7.5, color=PALETTE["cyclenet"])
    ax_bot.text(8.02, it_mse - 0.0016, rf"iTransformer ({it_mse:.4f})",
                ha="right", va="top", fontsize=7.5, color=PALETTE["itransformer"])

    for x0, _, val, sd, _, _ in bar_specs:
        if val > 0.80:
            ax_top.text(x0, val + sd + 0.03, f"${val:.3f}$", ha="center", va="bottom",
                        fontsize=7.8, color="#2D3748")
        else:
            lbl_txt = rf"$\mathbf{{{val:.4f}}}$" if x0 > 7.4 else f"${val:.3f}$"
            txt_col = "#8F1630" if x0 > 7.4 else "#2D3748"
            ax_bot.text(x0, val + sd + 0.0014, lbl_txt, ha="center", va="bottom",
                        fontsize=7.5 if x0 > 7.4 else 7.3, color=txt_col)

    ax_top.text(1.08, 1.24, r"$-53.6\%$", ha="center", va="center", fontsize=8.0, color="#1E4E79",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EEF4FA", ec="#9AB7D3", lw=0.7))
    ax_top.text(3.76, 1.24, r"$-65.1\%$", ha="center", va="center", fontsize=8.0, color="#B54A14",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FDF2EA", ec="#F3B787", lw=0.7))
    ax_top.text(6.44, 1.24, r"最优 $0.4397$（$-5.1\%$）", ha="center", va="center", fontsize=8.0, color="#8F1630",
                bbox=dict(boxstyle="round,pad=0.24", fc="#FBECEF", ec="#E7A3AD", lw=0.7))

    ax_top.spines["bottom"].set_visible(False)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)

    d = 0.012
    kwargs_t = dict(transform=ax_top.transAxes, color="#333333", clip_on=False, lw=1.0)
    ax_top.plot((-d, +d), (-d * 2.4, +d * 2.4), **kwargs_t)
    kwargs_b = dict(transform=ax_bot.transAxes, color="#333333", clip_on=False, lw=1.0)
    ax_bot.plot((-d, +d), (1 - d * 0.9, 1 + d * 0.9), **kwargs_b)

    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels(labels, fontsize=8.0)
    trans_x = ax_bot.get_xaxis_transform()
    ax_bot.text(0.72, -0.145, r"\textbf{问题一：LSTM}", ha="center", va="top", fontsize=8.4,
                color="#1E4E79", transform=trans_x)
    ax_bot.text(3.40, -0.145, r"\textbf{问题二：Transformer}", ha="center", va="top", fontsize=8.4,
                color="#B54A14", transform=trans_x)
    ax_bot.text(6.44, -0.145, r"\textbf{问题三：SpecGate-Net}", ha="center", va="top", fontsize=8.4,
                color="#8F1630", transform=trans_x)

    ax_bot.set_ylabel(r"长程预测 ($O=336\,\mathrm{h}$) 测试集 7 变量 MSE ($\downarrow$)", y=0.68)
    ax_top.set_title(r"(b) 三类方法各阶段改进的长程预测误差对比（$O=336\,\mathrm{h}$，断轴视图）")

    save_pub_fig(fig, "fig2_feature_and_evolution")
