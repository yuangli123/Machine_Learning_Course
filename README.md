# 基于多变量时序建模的电力变压器油温预测研究

研究生机器学习课程结课研究报告配套代码库（**ETTh1** 严格 $6{:}2{:}2$ 无泄露划分，面向短程 $I{=}96\,\mathrm{h}\to O{=}96\,\mathrm{h}$ 与长程 $I{=}96\,\mathrm{h}\to O{=}336\,\mathrm{h}$ 多变量预测，统一 5 组随机种子 $\{42, 1024, 2025, 2026, 3407\}$ 评估）。

项目目录、模型库、实验脚本与矢量绘图模块均**严格按照论文第 1–5 章的叙述结构一一对应组织**。

---

## 项目结构（与论文章节一一对应）

```text
Project/
├── run_all.py                             # 顶层统一入口：按论文第 1–5 章顺序汇总/复现实验并生成全套矢量图
│
├── data/                                  # 数据加载与第 1.4 节候选特征工程
│   ├── dataset.py                         # 严格 6:2:2 无泄露数据划分与仅基于训练集的 Z-score 标准化
│   └── features.py                        # 第 1.4 节：日历循环编码、电力物理衍生与因果时序动态特征构造
│
├── engine/                                # 统一训练与双域损失引擎
│   ├── losses.py                          # 时域 MSE/Huber + 频域 L1 + 非对角复数稀疏正则双域联合损失
│   └── trainer.py                         # 统一 5 种子训练、学习率预热、早停、Model EMA 与指标聚合
│
├── models/                                # 按论文第 2–5 章划分的全部模型架构
│   ├── common.py                          # 共享基础组件（RevIN, MovingAvg, MultiScaleConvStem, RMSNorm, SwiGLU, RoPE）
│   ├── p1_lstm.py                         # 第 2 章（问题一）：LSTM-v1 / LSTM-v2 / LSTM-v3
│   ├── p2_transformer.py                  # 第 3 章（问题二）：Trans-v1 / Trans-v2 / Trans-v3
│   ├── p3_specgate_v1.py                  # 第 4.1 节（问题三基准）：SpecGate-Net v1（含 6 组消融开关）
│   ├── p3_explorations.py                 # 第 4.2 节（问题三探索）：SpecGate-Net v2 / WaveKAN-Mix / SpecSSM-Net
│   ├── p3_specgate_v3.py                  # 第 4.3 节（问题三主模型）：SpecGate-Net v3 & v3-Lite（内置物理解析导出）
│   └── baselines.py                       # 第 5 章（公开基线）：DLinear / PatchTST / iTransformer / TimeMixer / CycleNet
│
├── experiments/                           # 按论文第 1–5 章顺序组织的实验脚本
│   ├── common.py                          # 统一路径、随机种子、训练调度与论文三线表打印工具
│   ├── ch1_eda_and_features.py            # 第 1 章：统计性分析（表 1、表 3）与 13 组特征筛选（F0–F12）
│   ├── ch2_problem1_lstm.py               # 第 2 章：问题一 LSTM-v1/v2/v3 及单种子特征对照（表 4）
│   ├── ch3_problem2_transformer.py        # 第 3 章：问题二 Trans-v1/v2/v3 及单种子特征对照（表 5）
│   ├── ch4_problem3_specgate.py           # 第 4 章：问题三演进探索、6 组消融与物理表征导出（表 7、表 8）
│   └── ch5_baselines_benchmark.py         # 第 5 章：5 个公开前沿基线复现与全模型横向汇总（表 9）
│
├── plotting/                              # 按论文章节与正文图号 (图 1–图 10) 组织的出版级矢量绘图包
│   ├── style.py                           # XeLaTeX PGF 主题（宋体 + Times New Roman，NPG/Okabe-Ito 配色）
│   ├── ch1_figures.py                     # 第 1 章：图 1（分布与频带相关性）、图 2（特征筛选与断轴演进）
│   ├── ch4_figures.py                     # 第 4 章：图 4（消融与频带门控）、图 5（SpecGate-Net v3 物理可解释性）
│   ├── ch5_figures.py                     # 第 5 章：图 6（基准与帕累托）、图 7（通道热力图）、图 8（收敛）、图 9（油温曲线）、图 10（残差与校准）
│   └── build_all_figures.py               # 一键生成全部 9 幅 Python 矢量 PDF（支持 --chapter / --figs 筛选）
│
├── results/                               # 完整保存的真实 5 种子 GPU 实验日志、测试集预测矩阵与物理表征
└── paper/                                 # 完整中文 LaTeX 论文源码与 10 幅干净矢量图 (fig1–fig10)
    ├── main.tex                           # 论文主源码 (XeLaTeX + BibTeX)
    ├── references.bib                     # 参考文献库
    ├── figures/                           # 严格对应正文图 1–图 10 的 10 幅 PDF（含图 3 TikZ 源码）
    └── main.pdf                           # 编译输出的最终 PDF 报告
```

---

## 快速复现指南

### 1. 一键查看论文全部定量表格（基于已保存的 5 种子日志）

```bash
cd Project
python run_all.py --summary
```

### 2. 按章节单独运行实验

```bash
# 第 1 章：统计诊断（表 1、表 3）与 13 组特征筛选（F0–F12）
python -m experiments.ch1_eda_and_features --eda-only
python -m experiments.ch1_eda_and_features --run

# 第 2 章（问题一）：LSTM-v1 / v2 / v3
python -m experiments.ch2_problem1_lstm --run --include-feat-ablation

# 第 3 章（问题二）：Trans-v1 / v2 / v3
python -m experiments.ch3_problem2_transformer --run --include-feat-ablation

# 第 4 章（问题三）：SpecGate-Net 演进、消融与物理表征导出
python -m experiments.ch4_problem3_specgate --run --part all

# 第 5 章：5 个公开基线复现与全模型横向汇总
python -m experiments.ch5_baselines_benchmark --run
```

### 3. 一键重绘论文全部矢量插图（图 1、2、4–10）

```bash
# 生成全部 9 幅 Python 矢量 PDF（需系统已安装 XeLaTeX 以渲染宋体 + Times New Roman）
python plotting/build_all_figures.py

# 按章节或正文图号单独生成
python plotting/build_all_figures.py --chapter 1 4
python plotting/build_all_figures.py --figs 2 5 6
```

### 4. 编译 LaTeX 论文

```bash
cd paper
xelatex main.tex && bibtex main && xelatex main.tex && xelatex main.tex
```

---

## 运行环境
- Python 3.8+、PyTorch 2.2.2+cu121、NumPy、Pandas、SciPy、Matplotlib、Seaborn
- TeX Live 2023（XeLaTeX + xeCJK + BibTeX）
- 实测平台：NVIDIA GeForce RTX 3060 Laptop GPU
