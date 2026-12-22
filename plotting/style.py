"""
统一出版级矢量绘图样式 (Publication-Grade XeLaTeX PGF Theme)
=============================================================
统一约束全论文插图排版风格：
  - 中文：宋体 (SimSun)
  - 英文/数字/数学公式：Times New Roman (XeLaTeX PGF 后端 + xeCJK)
  - 配色：Nature (NPG) / Okabe-Ito 色盲友好配色方案
  - 公共组件：pub_heatmap() 矢量热力图、band_filter() 频带滤波与 save_pub_fig()
"""

from pathlib import Path

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = (
    PROJECT_ROOT / "data" / "etth1"
    if (PROJECT_ROOT / "data" / "etth1" / "train_set.csv").exists()
    else PROJECT_ROOT.parent
)
RES_DIR = PROJECT_ROOT / "results"
P2_DIR = RES_DIR / "phase2"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]

PALETTE = {
    "gt":            "#1A1A1A",
    "hist":          "#636363",
    "sg_pro_huber":  "#B2182B",
    "sg_pro_mse":    "#D6604D",
    "sg_pro_lite":   "#E64B35",
    "sg_v1":         "#F39B7F",
    "lstm_v1":       "#9ECAE1",
    "lstm_v2":       "#6BAED6",
    "lstm_v3":       "#3C5488",
    "trans_v1":      "#FDBE85",
    "trans_v2":      "#FD8D3C",
    "trans_v3":      "#D95F02",
    "dlinear":       "#66C2A5",
    "patchtst":      "#4DBBD5",
    "itransformer":  "#7570B3",
    "timemixer":     "#00A087",
    "cyclenet":      "#1B9E77",
    "wavekan":       "#D9A021",
    "specssm":       "#7E6148",
    "train":         "#3C5488",
    "val":           "#E69F00",
    "test":          "#B2182B",
    "pos":           "#00A087",
    "neg":           "#D6604D",
    "neutral":       "#7F8C8D",
}


def apply_pub_style():
    """配置 Seaborn + Matplotlib XeLaTeX PGF 宋体与 Times New Roman 样式。"""
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update({
        "pgf.texsystem": "xelatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
        "pgf.preamble": "\n".join([
            r"\usepackage{amsmath,amssymb,bm}",
            r"\usepackage{fontspec}",
            r"\usepackage{xeCJK}",
            r"\setmainfont{Times New Roman}",
            r"\setsansfont{Times New Roman}",
            r"\setmonofont{Consolas}",
            r"\setCJKmainfont{SimSun}",
            r"\setCJKsansfont{SimSun}",
            r"\setCJKmonofont{SimSun}",
        ]),
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.85,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.30,
        "savefig.dpi": 300,
    })


def band_filter(df: pd.DataFrame, lo_h: float, hi_h: float) -> np.ndarray:
    """对 7 维标准化序列执行理想频带滤波（周期区间 [lo_h, hi_h] 小时）。"""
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


def pub_heatmap(
    ax,
    data,
    xlabels,
    ylabels,
    cmap: str = "YlGnBu",
    vmin=None,
    vmax=None,
    fmt: str = "{:.3f}",
    fontsize: float = 7.6,
    cbar_label: str = "",
    cbar_shrink: float = 0.88,
    cbar_pad: float = 0.025,
):
    """兼容 Matplotlib XeLaTeX PGF 后端的出版级热力图绘制函数。"""
    arr = np.asarray(data, dtype=np.float64)
    ny, nx = arr.shape
    v0 = float(np.nanmin(arr)) if vmin is None else vmin
    v1 = float(np.nanmax(arr)) if vmax is None else vmax
    cmap_obj = sns.color_palette(cmap, as_cmap=True)
    norm = Normalize(vmin=v0, vmax=v1)
    mesh = ax.pcolormesh(arr, cmap=cmap_obj, norm=norm, edgecolors="white", linewidth=0.65)
    ax.invert_yaxis()
    ax.set_xlim(0, nx)
    ax.set_ylim(ny, 0)
    ax.set_xticks(np.arange(nx) + 0.5)
    ax.set_xticklabels(xlabels)
    ax.set_yticks(np.arange(ny) + 0.5)
    ax.set_yticklabels(ylabels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(ny):
        for j in range(nx):
            val = arr[i, j]
            r, g, b, _ = cmap_obj(norm(val))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            txt_col = "white" if lum < 0.52 else "#1A1A1A"
            ax.text(j + 0.5, i + 0.5, fmt.format(val), ha="center", va="center",
                    fontsize=fontsize, color=txt_col)
    cb = ax.figure.colorbar(mesh, ax=ax, shrink=cbar_shrink, pad=cbar_pad)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=8.4)
    cb.outline.set_linewidth(0.5)
    return mesh, cb


def save_pub_fig(fig, stem: str):
    """输出无损矢量 PDF（嵌入 XeLaTeX 宋体与 Times New Roman 字体）。"""
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved publication PDF: {pdf_path}", flush=True)
