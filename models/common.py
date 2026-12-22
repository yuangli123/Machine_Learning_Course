"""
公共基础模块 (Shared Building Blocks)
=====================================
集中存放跨章节复用的基础网络组件，供问题一 (LSTM)、问题二 (Transformer)、
问题三 (SpecGate-Net) 及第 5 章公开基线共同调用：
  - RevIN                   : 可逆实例归一化 (Kim et al., ICLR 2022)
  - MovingAvg               : 滑动平均趋势-波动分解层
  - MultiScaleConvStem      : 多尺度一维卷积局部形态嵌入 (k=3, 5, 7)
  - RMSNorm                 : 均方根层归一化
  - SwiGLU                  : 门控线性前馈网络
  - RotaryEmbedding         : 旋转位置编码 (RoPE)
  - RoPEMultiHeadAttention  : 支持可选 RoPE 的多头自注意力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """可逆实例归一化 (Kim et al., ICLR 2022)。"""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        if mode == "denorm":
            return self._denormalize(x)
        raise ValueError(f"Unsupported RevIN mode: {mode}")

    def _get_statistics(self, x: torch.Tensor):
        self.mean = torch.mean(x, dim=1, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + 1e-8)
        return x * self.stdev + self.mean


class MovingAvg(nn.Module):
    """边界复制填充的一维滑动平均趋势提取层。"""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        return self.avg(x_pad.permute(0, 2, 1)).permute(0, 2, 1)


class MultiScaleConvStem(nn.Module):
    """并行卷积核 k in {3, 5, 7} 的局部时序形态提取前端。"""

    def __init__(self, in_ch: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        d_sub = d_model // 3
        d_rem = d_model - 2 * d_sub
        self.c3 = nn.Conv1d(in_ch, d_sub, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(in_ch, d_sub, kernel_size=5, padding=2)
        self.c7 = nn.Conv1d(in_ch, d_rem, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.permute(0, 2, 1)
        h = torch.cat([self.c3(xt), self.c5(xt), self.c7(xt)], dim=1).permute(0, 2, 1)
        return self.drop(F.gelu(self.norm(h)))


class RMSNorm(nn.Module):
    """均方根归一化 (Zhang & Sennrich, NeurIPS 2019)。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """SwiGLU 门控前馈网络 (Shazeer, 2020)。"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.w12 = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(x1) * x2))


class RotaryEmbedding(nn.Module):
    """旋转位置编码 RoPE (Su et al., 2024)。"""

    def __init__(self, head_dim: int, max_len: int = 512):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def apply_rope(self, q: torch.Tensor, k: torch.Tensor):
        L = q.size(2)
        cos = self.cos_cached[:, :, :L, :]
        sin = self.sin_cached[:, :, :L, :]
        return (q * cos + self._rotate_half(q) * sin), (k * cos + self._rotate_half(k) * sin)


class RoPEMultiHeadAttention(nn.Module):
    """支持可选 RoPE 的缩放点积多头自注意力。"""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.15, use_rope: bool = True):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.use_rope = use_rope
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)
        if use_rope:
            self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.nhead, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q, k = self.rope.apply_rope(q, k)

        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.resid_drop(self.out_proj(out))
