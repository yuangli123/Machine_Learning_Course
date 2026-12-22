"""
论文第 5 章（公开前沿基线）：统一实验协议下的 5 个横向对比模型
==============================================================
  1. DLinear      (Zeng et al., AAAI 2023)  - 通道独立线性趋势-季节分解
  2. PatchTST     (Nie et al., ICLR 2023)   - 通道独立子序列分块 Transformer
  3. iTransformer (Liu et al., ICLR 2024)   - 变量轴倒置注意力 Transformer
  4. CycleNet     (Lin et al., NeurIPS 2024)- 可学习全局日周期残差网络
  5. TimeMixer    (Wang et al., ICLR 2024)  - 多尺度分解混合网络
"""

import torch
import torch.nn as nn

from .common import MovingAvg, RevIN


# ---------------------------------------------------------------------------
# 1. DLinear (AAAI 2023)
# ---------------------------------------------------------------------------
class DLinear(nn.Module):
    """Zeng et al., 'Are Transformers Effective for Time Series Forecasting?', AAAI 2023."""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        kernel_size: int = 25,
        individual: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.individual = individual
        self.moving_avg = MovingAvg(kernel_size)

        if self.individual:
            self.linear_seasonal = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(num_features)]
            )
            self.linear_trend = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(num_features)]
            )
        else:
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        trend = self.moving_avg(x)
        seasonal = x - trend
        trend = trend.permute(0, 2, 1)        # [B, C, L]
        seasonal = seasonal.permute(0, 2, 1)  # [B, C, L]

        if self.individual:
            out_s = torch.stack(
                [self.linear_seasonal[i](seasonal[:, i, :]) for i in range(self.num_features)],
                dim=1,
            )
            out_t = torch.stack(
                [self.linear_trend[i](trend[:, i, :]) for i in range(self.num_features)],
                dim=1,
            )
        else:
            out_s = self.linear_seasonal(seasonal)
            out_t = self.linear_trend(trend)

        return (out_s + out_t).permute(0, 2, 1)  # [B, pred_len, C]


# ---------------------------------------------------------------------------
# 2. PatchTST (ICLR 2023)
# ---------------------------------------------------------------------------
class PatchTST(nn.Module):
    """Nie et al., 'A Time Series is Worth 64 Words: Long-term Forecasting with Transformers', ICLR 2023."""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        nhead: int = 4,
        e_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.patch_len = patch_len
        self.stride = stride

        self.revin = RevIN(num_features, affine=True)
        # Pad end by stride (official PatchTST ReplicationPad1d)
        self.padding_patch = nn.ReplicationPad1d((0, stride))
        self.num_patches = (seq_len + stride - patch_len) // stride + 1

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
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
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        B, L, C = x.shape
        x = self.revin(x, "norm")
        # Channel-Independent reshaping: [B*C, L]
        xc = x.permute(0, 2, 1).contiguous()           # [B, C, L]
        xc = self.padding_patch(xc)                    # [B, C, L+stride]
        patches = xc.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B, C, Np, P]
        patches = patches.reshape(B * C, self.num_patches, self.patch_len)

        h = self.embed_drop(self.patch_proj(patches) + self.pos_embed)
        h = self.encoder(h)                            # [B*C, Np, d_model]
        h = self.head_drop(h.reshape(B * C, -1))
        out = self.head(h).view(B, C, self.pred_len).permute(0, 2, 1)  # [B, pred_len, C]

        return self.revin(out, "denorm")


# ---------------------------------------------------------------------------
# 3. iTransformer (ICLR 2024)
# ---------------------------------------------------------------------------
class iTransformer(nn.Module):
    """Liu et al., 'iTransformer: Inverted Transformers Are Effective for Time Series Forecasting', ICLR 2024."""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        d_model: int = 128,
        nhead: int = 4,
        e_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features

        self.revin = RevIN(num_features, affine=False)
        self.inv_embed = nn.Sequential(
            nn.Linear(seq_len, d_model),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers)
        self.projector = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        x = self.revin(x, "norm")
        # Invert dimensions: treat each variate's whole sequence as one token -> [B, C, L]
        tokens = self.inv_embed(x.permute(0, 2, 1))   # [B, C, d_model]
        h = self.encoder(tokens)                      # [B, C, d_model]
        out = self.projector(h).permute(0, 2, 1)      # [B, pred_len, C]
        return self.revin(out, "denorm")


# ---------------------------------------------------------------------------
# 4. CycleNet (NeurIPS 2024 Spotlight)
# ---------------------------------------------------------------------------
class CycleNet(nn.Module):
    """
    Lin et al., 'CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns',
    NeurIPS 2024 Spotlight. Implements Residual Cycle Forecasting (RCF) with Linear/MLP backbone.
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        cycle_len: int = 24,
        d_model: int = 256,
        use_mlp: bool = True,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.cycle_len = cycle_len
        self.use_mlp = use_mlp

        # Learnable Recurrent Cycle Q [cycle_len, C]
        self.cycle_queue = nn.Parameter(torch.zeros(cycle_len, num_features))

        if use_mlp:
            self.backbone = nn.Sequential(
                nn.Linear(seq_len, d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, pred_len),
            )
        else:
            self.backbone = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor, aux=None) -> torch.Tensor:
        # Instance mean-centering (official CycleNet uses mean subtraction)
        mean = x.mean(dim=1, keepdim=True).detach()
        xc = x - mean

        if aux is not None:
            k_in = "hod_in" if self.cycle_len == 24 else "how_in"
            k_out = "hod_out" if self.cycle_len == 24 else "how_out"
            c_in = self.cycle_queue[aux[k_in]]
            c_out = self.cycle_queue[aux[k_out]]
        else:
            c_in = 0.0
            c_out = 0.0

        res_in = (xc - c_in).permute(0, 2, 1)  # [B, C, L]
        res_out = self.backbone(res_in).permute(0, 2, 1)
        return res_out + c_out + mean


# ---------------------------------------------------------------------------
# 5. TimeMixer (ICLR 2024)
# ---------------------------------------------------------------------------
class TimeMixer(nn.Module):
    """
    Wang et al., 'TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting', ICLR 2024.
    Implements Multi-Scale Past-Decomposable-Mixing (PDM) with bottom-up seasonal mixing,
    top-down trend mixing, and Future-Multipredictor-Mixing (FMM).
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        down_sampling_layers: int = 2,
        d_model: int = 32,
        e_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.num_scales = down_sampling_layers + 1  # scales: 96, 48, 24
        self.scale_lens = [seq_len // (2 ** i) for i in range(self.num_scales)]

        self.revin = RevIN(num_features, affine=False)
        self.decomps = nn.ModuleList([MovingAvg(kernel_size=25 if l >= 48 else 13) for l in self.scale_lens])
        self.down_pool = nn.AvgPool1d(kernel_size=2, stride=2)

        # Bottom-up seasonal mixers (fine -> coarse) & Top-down trend mixers (coarse -> fine)
        self.e_layers = e_layers
        self.bu_mixers = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(self.scale_lens[s], self.scale_lens[s + 1]),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.scale_lens[s + 1], self.scale_lens[s + 1]),
                )
                for s in range(self.num_scales - 1)
            ])
            for _ in range(e_layers)
        ])
        self.td_mixers = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(self.scale_lens[s + 1], self.scale_lens[s]),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.scale_lens[s], self.scale_lens[s]),
                )
                for s in range(self.num_scales - 1)
            ])
            for _ in range(e_layers)
        ])

        # Future-Multipredictor-Mixing (FMM) heads per scale
        self.predictors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(l, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, pred_len),
            )
            for l in self.scale_lens
        ])
        self.lin_skips = nn.ModuleList([nn.Linear(l, pred_len) for l in self.scale_lens])
        self.scale_weights = nn.Parameter(torch.ones(self.num_scales) / self.num_scales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 96, 7]
        xn = self.revin(x, "norm")

        # Build multi-scale pyramid [B, C, L_s]
        scales = [xn.permute(0, 2, 1)]
        for _ in range(self.num_scales - 1):
            scales.append(self.down_pool(scales[-1]))

        # PDM layers
        for layer in range(self.e_layers):
            seasonals, trends = [], []
            for s in range(self.num_scales):
                xs_t = scales[s].permute(0, 2, 1)  # [B, L_s, C]
                tr = self.decomps[s](xs_t).permute(0, 2, 1)
                se = scales[s] - tr
                trends.append(tr)
                seasonals.append(se)

            # Bottom-up seasonal mixing: fine -> coarse
            for s in range(self.num_scales - 1):
                seasonals[s + 1] = seasonals[s + 1] + self.bu_mixers[layer][s](seasonals[s])

            # Top-down trend mixing: coarse -> fine
            for s in reversed(range(self.num_scales - 1)):
                trends[s] = trends[s] + self.td_mixers[layer][s](trends[s + 1])

            scales = [scales[s] + seasonals[s] + trends[s] for s in range(self.num_scales)]

        # Future Multipredictor Mixing
        w = torch.softmax(self.scale_weights, dim=0)
        y_sum = 0.0
        for s in range(self.num_scales):
            y_s = (self.lin_skips[s](scales[s]) + self.predictors[s](scales[s])).permute(0, 2, 1)
            y_sum = y_sum + w[s] * y_s

        return self.revin(y_sum, "denorm")
