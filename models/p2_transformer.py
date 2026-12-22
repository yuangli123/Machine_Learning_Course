"""
论文第 3 章（问题二）：基于 Transformer 的三代演进模型
=====================================================
  - TransV1 (VanillaTransformer)        : 第 3.1 节基准模型，标准 2+1 编解码 Transformer (48h+全零占位)
  - TransV2 (DeepDeStatConvTransformer) : 第 3.2 节改进一，去均值/Q24/多尺度卷积 + 4 层 Pre-RMSNorm/RoPE/SwiGLU + 步长查询解码
  - TransV3 (DualAxisPatchTransformer)  : 第 3.2 节改进二，重叠分块 (P=16, S=8) + 3 层时间/变量双轴交替注意力
"""

import math
import torch
import torch.nn as nn

from .common import (
    MovingAvg,
    MultiScaleConvStem,
    RevIN,
    RMSNorm,
    RoPEMultiHeadAttention,
    SwiGLU,
)


# ---------------------------------------------------------------------------
# 3.1 基准模型：Trans-v1
# ---------------------------------------------------------------------------
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class VanillaTransformer(nn.Module):
    """问题二基准模型 (Trans-v1)：标准多变量编码器-解码器 Transformer。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        label_len: int = 48,
        d_model: int = 128,
        nhead: int = 4,
        e_layers: int = 2,
        d_layers: int = 1,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        use_revin: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.label_len = min(label_len, seq_len)
        self.use_revin = use_revin

        if self.use_revin:
            self.revin = RevIN(num_features, affine=True)

        self.enc_embed = nn.Linear(num_features, d_model)
        self.dec_embed = nn.Linear(num_features, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(
            d_model, max_len=max(seq_len, label_len + pred_len) + 16
        )
        self.embed_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=d_layers)
        self.out_proj = nn.Linear(d_model, num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_revin:
            x = self.revin(x, "norm")

        B, _, C = x.shape
        enc_in = self.embed_drop(self.pos_enc(self.enc_embed(x)))
        memory = self.encoder(enc_in)

        zeros = torch.zeros(B, self.pred_len, C, device=x.device, dtype=x.dtype)
        dec_raw = torch.cat([x[:, -self.label_len :, :], zeros], dim=1)
        dec_in = self.embed_drop(self.pos_enc(self.dec_embed(dec_raw)))

        dec_out = self.decoder(dec_in, memory)
        y = self.out_proj(dec_out)[:, -self.pred_len :, :]

        if self.use_revin:
            y = self.revin(y, "denorm")
        return y


# ---------------------------------------------------------------------------
# 3.2 改进一：Trans-v2 (深层卷积 Transformer)
# ---------------------------------------------------------------------------
class ModernTransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.15, use_rope: bool = True):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = RoPEMultiHeadAttention(d_model, nhead, dropout=dropout, use_rope=use_rope)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class DeepDeStatConvTransformer(nn.Module):
    """问题二改进一 (Trans-v2)：去均值/Q24/多尺度卷积 + 4 层 Pre-RMSNorm/RoPE/SwiGLU + 步长查询解码。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        d_model: int = 256,
        nhead: int = 8,
        e_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.15,
        d_cal: int = 0,
        d_phys: int = 0,
        use_global_cycle: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.d_cal = d_cal
        self.d_phys = d_phys
        self.use_global_cycle = use_global_cycle

        if self.use_global_cycle:
            self.cycle_bank = nn.Parameter(torch.zeros(24, num_features))

        self.moving_avg = MovingAvg(kernel_size=25)
        self.trend_linear = nn.Linear(seq_len, pred_len)
        nn.init.constant_(self.trend_linear.weight, 1.0 / seq_len)
        nn.init.zeros_(self.trend_linear.bias)

        in_ch = num_features + d_cal + d_phys
        self.stem = MultiScaleConvStem(in_ch, d_model, dropout=dropout)
        self.encoder = nn.ModuleList(
            [ModernTransformerBlock(d_model, nhead, d_ff, dropout=dropout, use_rope=True) for _ in range(e_layers)]
        )
        self.enc_norm = RMSNorm(d_model)

        self.horizon_queries = nn.Parameter(torch.randn(1, pred_len, d_model) * 0.02)
        if d_cal > 0:
            self.future_cal_proj = nn.Linear(d_cal, d_model)
        self.dec_norm1 = RMSNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.dec_norm2 = RMSNorm(d_model)
        self.dec_ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.out_proj = nn.Linear(d_model, num_features)

    def forward(self, x: torch.Tensor, aux=None) -> torch.Tensor:
        B = x.size(0)
        mean = x.mean(dim=1, keepdim=True).detach()
        xc = x - mean

        if self.use_global_cycle and aux is not None:
            c_in = self.cycle_bank[aux["hod_in"]]
            c_out = self.cycle_bank[aux["hod_out"]]
            xc = xc - c_in
        else:
            c_out = 0.0

        trend = self.moving_avg(xc)
        seasonal = xc - trend
        y_trend = self.trend_linear(trend.permute(0, 2, 1)).permute(0, 2, 1)

        feats = [seasonal]
        if self.d_cal > 0 and aux is not None:
            feats.append(aux["x_cal"])
        if self.d_phys > 0 and aux is not None:
            xp = aux["x_phys"]
            xp = xp - xp.mean(dim=1, keepdim=True).detach()
            feats.append(xp)
        h = self.stem(torch.cat(feats, dim=-1))

        for blk in self.encoder:
            h = blk(h)
        mem = self.enc_norm(h)

        q = self.horizon_queries.expand(B, -1, -1)
        if self.d_cal > 0 and aux is not None:
            q = q + self.future_cal_proj(aux["y_cal"])
        attn_out, _ = self.cross_attn(self.dec_norm1(q), mem, mem)
        q = q + attn_out
        q = q + self.dec_ffn(self.dec_norm2(q))
        y_seasonal = self.out_proj(q)

        return y_trend + y_seasonal + c_out + mean


# ---------------------------------------------------------------------------
# 3.2 改进二：Trans-v3 (双轴分块 Transformer)
# ---------------------------------------------------------------------------
class DualAxisBlock(nn.Module):
    """时间轴 RoPE 自注意力 + 零初始化门控变量轴自注意力 + SwiGLU 前馈层。"""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.2):
        super().__init__()
        self.norm_t = RMSNorm(d_model)
        self.attn_t = RoPEMultiHeadAttention(d_model, nhead, dropout=dropout, use_rope=True)

        self.norm_c = RMSNorm(d_model)
        self.attn_c = RoPEMultiHeadAttention(d_model, nhead, dropout=dropout, use_rope=False)
        self.cd_gate = nn.Parameter(torch.zeros(1))

        self.norm_f = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, Np, D = x.shape

        xt = x.reshape(B * C, Np, D)
        xt = xt + self.attn_t(self.norm_t(xt))
        x = xt.view(B, C, Np, D)

        xc = x.permute(0, 2, 1, 3).contiguous().view(B * Np, C, D)
        xc_delta = self.attn_c(self.norm_c(xc))
        xc = xc + torch.tanh(self.cd_gate) * xc_delta
        x = xc.view(B, Np, C, D).permute(0, 2, 1, 3).contiguous()

        x = x + self.ffn(self.norm_f(x))
        return x


class DualAxisPatchTransformer(nn.Module):
    """问题二改进二 (Trans-v3)：重叠分块 (P=16, S=8) + 3 层双轴交替注意力 Transformer。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 160,
        nhead: int = 4,
        e_layers: int = 3,
        d_ff: int = 320,
        dropout: float = 0.2,
        use_global_cycle: bool = True,
        d_cal: int = 0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.patch_len = patch_len
        self.stride = stride
        self.use_global_cycle = use_global_cycle
        self.d_cal = d_cal

        if self.use_global_cycle:
            self.cycle_bank = nn.Parameter(torch.zeros(24, num_features))

        self.padding_patch = nn.ReplicationPad1d((0, stride))
        self.num_patches = (seq_len + stride - patch_len) // stride + 1

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.ch_embed = nn.Parameter(torch.randn(1, num_features, 1, d_model) * 0.02)
        self.embed_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [DualAxisBlock(d_model, nhead, d_ff, dropout=dropout) for _ in range(e_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

        if d_cal > 0:
            self.cal_head = nn.Sequential(
                nn.Linear(d_cal, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, num_features),
            )
            nn.init.zeros_(self.cal_head[-1].weight)
            nn.init.zeros_(self.cal_head[-1].bias)

    def forward(self, x: torch.Tensor, aux=None) -> torch.Tensor:
        B, L, C = x.shape
        mean = x.mean(dim=1, keepdim=True).detach()
        xc = x - mean

        if self.use_global_cycle and aux is not None:
            c_in = self.cycle_bank[aux["hod_in"]]
            c_out = self.cycle_bank[aux["hod_out"]]
            xc = xc - c_in
        else:
            c_out = 0.0

        xp = self.padding_patch(xc.permute(0, 2, 1).contiguous())
        patches = xp.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        h = self.embed_drop(self.patch_proj(patches) + self.ch_embed)

        for blk in self.blocks:
            h = blk(h)

        h = self.head_drop(self.final_norm(h).reshape(B * C, -1))
        y = self.head(h).view(B, C, self.pred_len).permute(0, 2, 1) + c_out

        if self.d_cal > 0 and aux is not None:
            y = y + self.cal_head(aux["y_cal"])

        return y + mean


# 论文规范别名 (Problem 2: Trans-v1 / v2 / v3)
TransV1 = VanillaTransformer
TransV2 = DeepDeStatConvTransformer
TransV3 = DualAxisPatchTransformer
