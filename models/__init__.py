"""
模型库统一导出（按论文第 2–5 章结构组织）
=========================================
  - 第 2 章（问题一 LSTM）        : LSTMv1, LSTMv2, LSTMv3
  - 第 3 章（问题二 Transformer） : TransV1, TransV2, TransV3
  - 第 4 章（问题三 SpecGate-Net）: SpecGateNetV1, SpecGateNetV2, WaveKANMix, SpecSSMNet, SpecGateNetV3
  - 第 5 章（公开前沿基线）       : DLinear, PatchTST, iTransformer, TimeMixer, CycleNet
"""

from .common import MovingAvg, MultiScaleConvStem, RevIN, RMSNorm, RoPEMultiHeadAttention, SwiGLU
from .p1_lstm import DeepResBiLSTMAttn, LSTMv1, LSTMv2, LSTMv3, MultivariateLSTM, SegDecompBiLSTM
from .p2_transformer import (
    DeepDeStatConvTransformer,
    DualAxisPatchTransformer,
    TransV1,
    TransV2,
    TransV3,
    VanillaTransformer,
)
from .p3_specgate_v1 import SpecGateNet, SpecGateNetV1
from .p3_explorations import SpecGateNetV2, SpecSSMNet, ThermalRCSSMLayer, WaveKANMix
from .p3_specgate_v3 import SpecGateNetPro, SpecGateNetV3
from .baselines import CycleNet, DLinear, PatchTST, TimeMixer, iTransformer

__all__ = [
    # 公共基础组件
    "RevIN",
    "MovingAvg",
    "MultiScaleConvStem",
    "RMSNorm",
    "SwiGLU",
    "RoPEMultiHeadAttention",
    "ThermalRCSSMLayer",
    # 问题一：LSTM (Ch. 2)
    "LSTMv1",
    "LSTMv2",
    "LSTMv3",
    "MultivariateLSTM",
    "DeepResBiLSTMAttn",
    "SegDecompBiLSTM",
    # 问题二：Transformer (Ch. 3)
    "TransV1",
    "TransV2",
    "TransV3",
    "VanillaTransformer",
    "DeepDeStatConvTransformer",
    "DualAxisPatchTransformer",
    # 问题三：SpecGate-Net (Ch. 4)
    "SpecGateNetV1",
    "SpecGateNet",
    "SpecGateNetV2",
    "WaveKANMix",
    "SpecSSMNet",
    "SpecGateNetV3",
    "SpecGateNetPro",
    # 公开前沿基线 (Ch. 5)
    "DLinear",
    "PatchTST",
    "iTransformer",
    "TimeMixer",
    "CycleNet",
]
