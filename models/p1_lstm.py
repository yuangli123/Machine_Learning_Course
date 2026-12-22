"""
论文第 2 章（问题一）：基于长短期记忆网络 (LSTM) 的三代演进模型
===============================================================
  - LSTMv1 (MultivariateLSTM)  : 第 2.1 节基准模型，2 层单向 LSTM + 注意力池化直接解码
  - LSTMv2 (DeepResBiLSTMAttn) : 第 2.2 节改进一，去均值/Q24/趋势分解 + 多尺度卷积 + 3 层残差 BiLSTM + 步长查询交叉注意力
  - LSTMv3 (SegDecompBiLSTM)   : 第 2.2 节改进二，按通道 8h 分段 (12 步) + 门控残差 BiLSTM + 零初始化跨通道混合
"""

import torch
import torch.nn as nn

from .common import MovingAvg, MultiScaleConvStem, RevIN


# ---------------------------------------------------------------------------
# 2.1 基准模型：LSTM-v1
# ---------------------------------------------------------------------------
class MultivariateLSTM(nn.Module):
    """问题一基准模型 (LSTM-v1)：编码—直接输出多变量 LSTM。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.15,
        use_revin: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.use_revin = use_revin

        if self.use_revin:
            self.revin = RevIN(num_features, affine=True)

        self.input_proj = nn.Linear(num_features, hidden_size)
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.attn_score = nn.Linear(hidden_size, 1)

        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, pred_len * num_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_revin:
            x = self.revin(x, "norm")

        h_in = self.input_proj(x)
        out, (h_n, _) = self.lstm(h_in)
        out = self.norm(out)

        attn_w = torch.softmax(self.attn_score(out), dim=1)
        ctx = torch.sum(attn_w * out, dim=1)
        last_h = h_n[-1]

        fused = torch.cat([last_h, ctx], dim=-1)
        y = self.head(fused).view(-1, self.pred_len, self.num_features)

        if self.use_revin:
            y = self.revin(y, "denorm")
        return y


# ---------------------------------------------------------------------------
# 2.2 改进一：LSTM-v2 (深层残差双向 LSTM)
# ---------------------------------------------------------------------------
class ResidualBiLSTMBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.15):
        super().__init__()
        assert d_model % 2 == 0
        self.norm = nn.LayerNorm(d_model)
        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.bilstm(self.norm(x))
        return x + self.drop(self.proj(h))


class DeepResBiLSTMAttn(nn.Module):
    """问题一改进一 (LSTM-v2)：去均值与趋势-波动分解 + 多尺度卷积 + 3 层残差 BiLSTM + 步长查询交叉注意力解码。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        d_model: int = 256,
        num_layers: int = 3,
        nhead: int = 8,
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
        self.blocks = nn.ModuleList(
            [ResidualBiLSTMBlock(d_model, dropout=dropout) for _ in range(num_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)

        self.horizon_queries = nn.Parameter(torch.randn(1, pred_len, d_model) * 0.02)
        if d_cal > 0:
            self.future_cal_proj = nn.Linear(d_cal, d_model)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.dec_norm1 = nn.LayerNorm(d_model)
        self.dec_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.dec_norm2 = nn.LayerNorm(d_model)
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
        enc_in = torch.cat(feats, dim=-1)

        h = self.stem(enc_in)
        for blk in self.blocks:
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
# 2.2 改进二：LSTM-v3 (分段门控双向 LSTM)
# ---------------------------------------------------------------------------
class ExponentialGatedBiLSTMBlock(nn.Module):
    """带 Sigmoid 门控调制的残差双向 LSTM 模块。"""

    def __init__(self, d_model: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        h, _ = self.bilstm(xn)
        g = torch.sigmoid(self.gate(xn)) * 2.0
        return x + self.drop(self.out_proj(h * g))


class SegDecompBiLSTM(nn.Module):
    """问题一改进二 (LSTM-v3)：按通道 8h 分段 (12 步) + 门控 BiLSTM + 零初始化跨通道混合。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        seg_len: int = 8,
        d_model: int = 192,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_global_cycle: bool = True,
        d_cal: int = 0,
        d_phys: int = 0,
    ):
        super().__init__()
        assert seq_len % seg_len == 0
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.seg_len = seg_len
        self.num_segs = seq_len // seg_len
        self.use_global_cycle = use_global_cycle
        self.d_cal = d_cal
        self.d_phys = d_phys

        if self.use_global_cycle:
            self.cycle_bank = nn.Parameter(torch.zeros(24, num_features))

        self.moving_avg = MovingAvg(kernel_size=25)
        self.trend_linear = nn.Linear(seq_len, pred_len)
        nn.init.constant_(self.trend_linear.weight, 1.0 / seq_len)
        nn.init.zeros_(self.trend_linear.bias)

        self.seg_embed = nn.Sequential(
            nn.Linear(seg_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_segs, d_model) * 0.02)

        self.blocks = nn.ModuleList(
            [ExponentialGatedBiLSTMBlock(d_model, dropout=dropout) for _ in range(num_layers)]
        )
        self.ch_norm = nn.LayerNorm(d_model)
        self.ch_mixer = nn.Linear(num_features, num_features)
        nn.init.zeros_(self.ch_mixer.weight)
        nn.init.zeros_(self.ch_mixer.bias)

        self.head_norm = nn.LayerNorm(d_model)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.num_segs * d_model, pred_len)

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

        trend = self.moving_avg(xc)
        seasonal = xc - trend
        y_trend = self.trend_linear(trend.permute(0, 2, 1)).permute(0, 2, 1)

        xs = seasonal.permute(0, 2, 1).contiguous().view(B * C, self.num_segs, self.seg_len)
        h = self.seg_embed(xs) + self.pos_embed

        for blk in self.blocks:
            h = blk(h)

        h_4d = h.view(B, C, self.num_segs, -1)
        h_mix = self.ch_mixer(self.ch_norm(h_4d).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        h = (h_4d + h_mix).reshape(B * C, self.num_segs, -1)

        h = self.head_drop(self.head_norm(h).reshape(B * C, -1))
        y_seasonal = self.head(h).view(B, C, self.pred_len).permute(0, 2, 1)

        y = y_trend + y_seasonal + c_out
        if self.d_cal > 0 and aux is not None:
            y = y + self.cal_head(aux["y_cal"])

        return y + mean


# 论文规范别名 (Problem 1: LSTM-v1 / v2 / v3)
LSTMv1 = MultivariateLSTM
LSTMv2 = DeepResBiLSTMAttn
LSTMv3 = SegDecompBiLSTM
