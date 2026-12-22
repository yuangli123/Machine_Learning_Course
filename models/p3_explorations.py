"""
论文第 4.2 节（问题三探索路径）：三条中间改进方案
=================================================
  1. SpecGateNetV2 : 路径一，引入全局 24h 日周期模板 Q24、鲁棒直流锚点与低秩通道线性层
  2. WaveKANMix    : 路径二，3 级正交 Haar 小波分解 + 4 阶切比雪夫多项式 KAN 层
  3. SpecSSMNet    : 路径三，16 组热阻-热容 (RC) 因果对角状态空间 (ThermalRCSSMLayer) + ModernTCN + 复数相位混合
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 共享探索组件：鲁棒直流锚点、通道自适应低秩线性层与热容对角状态空间层
# =============================================================================
class RobustChannelAnchor(nn.Module):
    """逐通道凸组合鲁棒基线锚点（窗口均值 / 中位数 / 尾部指数均值）。"""

    def __init__(self, seq_len: int, num_features: int):
        super().__init__()
        t = torch.arange(seq_len, dtype=torch.float32)
        tail_w = torch.exp((t - (seq_len - 1)) / 24.0)
        tail_w = tail_w / tail_w.sum()
        self.register_buffer("tail_w", tail_w.view(1, seq_len, 1))
        self.anchor_logits = nn.Parameter(
            torch.tensor([[2.0, 0.0, 0.0]]).repeat(num_features, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu_mean = x.mean(dim=1, keepdim=True).detach()
        mu_med = x.median(dim=1, keepdim=True).values.detach()
        mu_tail = (x * self.tail_w).sum(dim=1, keepdim=True).detach()

        w = torch.softmax(self.anchor_logits, dim=-1)
        return (
            w[:, 0].view(1, 1, -1) * mu_mean
            + w[:, 1].view(1, 1, -1) * mu_med
            + w[:, 2].view(1, 1, -1) * mu_tail
        )


class ChannelAdaptiveLinear(nn.Module):
    """共享线性主干 + 逐通道 FiLM 缩放与低秩残差投影。"""

    def __init__(self, seq_len: int, pred_len: int, num_features: int, rank: int = 4, init_avg: bool = False):
        super().__init__()
        self.shared = nn.Linear(seq_len, pred_len)
        if init_avg:
            nn.init.constant_(self.shared.weight, 1.0 / seq_len)
            nn.init.zeros_(self.shared.bias)
        else:
            nn.init.zeros_(self.shared.weight)
            nn.init.zeros_(self.shared.bias)

        self.gamma = nn.Parameter(torch.ones(1, num_features, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_features, 1))
        self.u = nn.Parameter(torch.randn(num_features, seq_len, rank) * (0.02 / (rank ** 0.5)))
        self.v = nn.Parameter(torch.zeros(num_features, rank, pred_len))

    def forward(self, x_c: torch.Tensor) -> torch.Tensor:
        y_base = self.shared(x_c) * self.gamma + self.beta
        h = torch.einsum("bcl,clr->bcr", x_c, self.u)
        y_res = torch.einsum("bcr,cro->bco", h, self.v)
        return y_base + y_res


class ThermalRCSSMLayer(nn.Module):
    """
    物理热阻-热容 (RC) 因果对角状态空间层（同时作为 SpecSSM-Net 与 SpecGate-Net v3 支路 A 核心）：
    将 M=16 组正时间常数 tau_m = Softplus(theta_m) + 0.5 离散化为归一化因果指数卷积核。
    """

    def __init__(
        self,
        seq_len: int,
        num_features: int,
        state_dim: int = 16,
        kernel_len: int = 48,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.state_dim = state_dim
        self.kernel_len = min(kernel_len, seq_len)

        init_tau = torch.logspace(math.log10(2.0), math.log10(72.0), state_dim)
        self.log_tau = nn.Parameter(torch.log(torch.expm1(init_tau)))
        self.B_proj = nn.Parameter(torch.randn(num_features, state_dim) * 0.1)
        self.C_proj = nn.Parameter(torch.randn(num_features, state_dim) * (1.0 / state_dim))
        self.D_skip = nn.Parameter(torch.ones(1, num_features, 1))
        self.drop = nn.Dropout(dropout)
        self.register_buffer("t_rev", torch.arange(self.kernel_len - 1, -1, -1, dtype=torch.float32))

    def forward(self, x_c: torch.Tensor) -> torch.Tensor:
        tau = F.softplus(self.log_tau) + 0.5
        decay = torch.exp(-1.0 / tau)
        powers = decay.unsqueeze(1) ** self.t_rev.unsqueeze(0)
        norm_powers = powers / (powers.sum(dim=1, keepdim=True) + 1e-6)
        weights = self.B_proj * self.C_proj
        kernel = torch.matmul(weights, norm_powers).unsqueeze(1)

        x_pad = F.pad(x_c, (self.kernel_len - 1, 0), mode="replicate")
        y_conv = F.conv1d(x_pad, kernel, groups=self.num_features)
        return self.D_skip * x_c + self.drop(y_conv)


# =============================================================================
# 探索路径一：SpecGate-Net v2
# =============================================================================
class SpecGateNetV2(nn.Module):
    """探索路径一 (SpecGate-Net v2)：全局 24h 日周期模板 + 鲁棒直流锚点 + 通道低秩投影。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        low_cut: int = 3,
        mid_cut: int = 13,
        dropout: float = 0.15,
        use_global_cycle: bool = True,
        use_robust_anchor: bool = True,
        use_channel_adapt: bool = True,
        use_complex_cd: bool = True,
        use_low_ac_cd: bool = True,
        use_high_denoise: bool = True,
        use_horizon_gate: bool = True,
        d_cal: int = 0,
        d_phys: int = 0,
    ):
        super().__init__()
        assert seq_len % 24 == 0 and pred_len % 24 == 0
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.low_cut = low_cut
        self.mid_cut = mid_cut
        self.num_freq = seq_len // 2 + 1
        self.use_global_cycle = use_global_cycle
        self.use_robust_anchor = use_robust_anchor
        self.use_channel_adapt = use_channel_adapt
        self.use_complex_cd = use_complex_cd
        self.use_low_ac_cd = use_low_ac_cd
        self.use_high_denoise = use_high_denoise
        self.use_horizon_gate = use_horizon_gate
        self.d_cal = d_cal
        self.d_phys = d_phys

        if self.use_robust_anchor:
            self.anchor = RobustChannelAnchor(seq_len, num_features)
        if self.use_global_cycle:
            self.cycle_bank = nn.Parameter(torch.zeros(24, num_features))

        low_mask = torch.zeros(self.num_freq)
        low_mask[:low_cut] = 1.0
        mid_mask = torch.zeros(self.num_freq)
        mid_mask[low_cut:mid_cut] = 1.0
        high_mask = torch.zeros(self.num_freq)
        high_mask[mid_cut:] = 1.0
        self.register_buffer("low_mask", low_mask.view(1, -1, 1))
        self.register_buffer("mid_mask", mid_mask.view(1, -1, 1))
        self.register_buffer("high_mask", high_mask.view(1, -1, 1))

        self.harmonic_bins = [4, 8, 12]
        self.n_harm = len(self.harmonic_bins)

        if self.use_low_ac_cd:
            self.low_ac_mixer = nn.Linear(num_features, num_features)
            nn.init.zeros_(self.low_ac_mixer.weight)
            nn.init.zeros_(self.low_ac_mixer.bias)
        if self.use_channel_adapt:
            self.trend_proj = ChannelAdaptiveLinear(seq_len, pred_len, num_features, rank=4, init_avg=True)
        else:
            self.trend_proj = nn.Linear(seq_len, pred_len)
            nn.init.constant_(self.trend_proj.weight, 1.0 / seq_len)
            nn.init.zeros_(self.trend_proj.bias)

        if self.use_complex_cd:
            self.w_re = nn.Parameter(torch.zeros(self.n_harm, num_features, num_features))
            self.w_im = nn.Parameter(torch.zeros(self.n_harm, num_features, num_features))
            self.mix_drop = nn.Dropout(dropout)

        self.in_cycles = seq_len // 24
        self.out_cycles = pred_len // 24
        self.phase_conv = nn.Conv1d(
            self.in_cycles, self.in_cycles, kernel_size=5, padding=2,
            padding_mode="circular", groups=self.in_cycles,
        )
        self.phase_drop = nn.Dropout(dropout)
        self.day_proj = nn.Linear(self.in_cycles, self.out_cycles)
        nn.init.constant_(self.day_proj.weight, 1.0 / self.in_cycles)
        nn.init.zeros_(self.day_proj.bias)
        self.mid_ch_scale = nn.Parameter(torch.ones(1, 1, num_features))

        if self.use_channel_adapt:
            self.mid_res_proj = ChannelAdaptiveLinear(seq_len, pred_len, num_features, rank=4, init_avg=False)
        else:
            self.mid_res_proj = nn.Linear(seq_len, pred_len)
            nn.init.zeros_(self.mid_res_proj.weight)
            nn.init.zeros_(self.mid_res_proj.bias)

        self.high_tau_raw = nn.Parameter(torch.full((1, 1, num_features), -1.5))
        self.hf_dw1 = nn.Conv1d(num_features, num_features, 3, padding=1, dilation=1, groups=num_features)
        self.hf_dw2 = nn.Conv1d(num_features, num_features, 3, padding=2, dilation=2, groups=num_features)
        self.hf_dw4 = nn.Conv1d(num_features, num_features, 3, padding=4, dilation=4, groups=num_features)
        self.hf_drop = nn.Dropout(dropout)
        self.hf_ch_res = nn.Parameter(torch.zeros(num_features, num_features))
        self.hf_proj = nn.Linear(seq_len, pred_len)
        nn.init.zeros_(self.hf_proj.weight)
        nn.init.zeros_(self.hf_proj.bias)

        if self.d_phys > 0:
            self.phys_conv = nn.Conv1d(d_phys, d_phys, kernel_size=5, padding=2, groups=d_phys)
            self.phys_ch = nn.Linear(d_phys, num_features)
            self.phys_time = nn.Sequential(
                nn.Linear(seq_len, 16),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(16, pred_len),
            )
            nn.init.zeros_(self.phys_time[-1].weight)
            nn.init.zeros_(self.phys_time[-1].bias)
            self.phys_gate = nn.Parameter(torch.zeros(1, 1, num_features))

        if self.d_cal > 0:
            self.cal_head = nn.Sequential(
                nn.Linear(d_cal, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, num_features),
            )
            nn.init.zeros_(self.cal_head[-1].weight)
            nn.init.zeros_(self.cal_head[-1].bias)

        if self.use_horizon_gate:
            s = torch.linspace(0.0, 1.0, pred_len).unsqueeze(-1)
            self.register_buffer("s_coord", s)
            self.gate_mlp = nn.Sequential(
                nn.Linear(1, 24),
                nn.GELU(),
                nn.Linear(24, 3 * num_features),
            )
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)
            self.register_buffer("hf_prior", torch.exp(-2.5 * s).view(1, pred_len, 1))

    def sparsity_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0, device=self.low_mask.device)
        off_mask = 1.0 - torch.eye(self.num_features, device=self.low_mask.device)
        if self.use_complex_cd:
            mag = torch.sqrt(self.w_re ** 2 + self.w_im ** 2 + 1e-8)
            loss = loss + (mag * off_mask.unsqueeze(0)).mean()
        if self.use_high_denoise:
            loss = loss + (torch.abs(self.hf_ch_res) * off_mask).mean()
        return loss

    def forward(self, x: torch.Tensor, aux=None) -> torch.Tensor:
        B, L, C = x.shape
        mu = self.anchor(x) if self.use_robust_anchor else x.mean(dim=1, keepdim=True).detach()
        xc = x - mu

        if self.use_global_cycle and aux is not None:
            c_in = self.cycle_bank[aux["hod_in"]]
            c_out = self.cycle_bank[aux["hod_out"]]
            xc = xc - c_in
        else:
            c_out = 0.0

        Z = torch.fft.rfft(xc, dim=1)
        Z_low = Z * self.low_mask
        Z_mid = Z * self.mid_mask

        if self.use_complex_cd:
            idx = self.harmonic_bins
            z_sel = Z[:, idx, :]
            zr, zi = z_sel.real, z_sel.imag
            dr = torch.einsum("kij,bkj->bki", self.w_re, zr) - torch.einsum("kij,bkj->bki", self.w_im, zi)
            di = torch.einsum("kij,bkj->bki", self.w_re, zi) + torch.einsum("kij,bkj->bki", self.w_im, zr)
            Z_mid = Z_mid.clone()
            Z_mid[:, idx, :] = torch.complex(zr + self.mix_drop(dr), zi + self.mix_drop(di))

        Z_high = Z * self.high_mask
        if self.use_high_denoise:
            tau = F.softplus(self.high_tau_raw)
            mag = torch.abs(Z_high)
            Z_high = Z_high * (F.relu(mag - tau) / (mag + 1e-6))

        X_bands = torch.fft.irfft(torch.stack([Z_low, Z_mid, Z_high], dim=1), n=L, dim=2)
        x_low, x_mid, x_high = X_bands[:, 0], X_bands[:, 1], X_bands[:, 2]

        if self.use_low_ac_cd:
            x_low = x_low + self.low_ac_mixer(x_low)
        y_low = self.trend_proj(x_low.permute(0, 2, 1)).permute(0, 2, 1)

        xm = x_mid.permute(0, 2, 1).contiguous()
        folded = xm.view(B * C, self.in_cycles, 24)
        ref = folded + self.phase_drop(F.gelu(self.phase_conv(folded)))
        y_fold = (
            self.day_proj(ref.transpose(1, 2))
            .transpose(1, 2)
            .contiguous()
            .view(B, C, self.pred_len)
        )
        y_mid = (y_fold + self.mid_res_proj(xm)).permute(0, 2, 1) * self.mid_ch_scale

        xh = x_high.permute(0, 2, 1)
        hc = (self.hf_dw1(xh) + self.hf_dw2(xh) + self.hf_dw4(xh)) / 3.0
        xh_ref = xh + self.hf_drop(F.gelu(hc))
        if self.use_high_denoise:
            xh_ref = xh_ref + torch.einsum("ij,bjl->bil", self.hf_ch_res, xh_ref)
        y_high = self.hf_proj(xh_ref).permute(0, 2, 1)

        if self.use_horizon_gate:
            raw = self.gate_mlp(self.s_coord).view(1, self.pred_len, 3, C)
            g_low = 1.0 + 0.4 * torch.tanh(raw[:, :, 0, :])
            g_mid = 1.0 + 0.4 * torch.tanh(raw[:, :, 1, :])
            g_high = self.hf_prior * (2.0 * torch.sigmoid(raw[:, :, 2, :]))
            y_res = g_low * y_low + g_mid * y_mid + g_high * y_high
        else:
            y_res = y_low + y_mid + y_high

        if self.d_phys > 0 and aux is not None:
            xp = aux["x_phys"]
            xp = xp - xp.mean(dim=1, keepdim=True).detach()
            xp = xp + F.gelu(self.phys_conv(xp.permute(0, 2, 1)).permute(0, 2, 1))
            yp = self.phys_time(self.phys_ch(xp).permute(0, 2, 1)).permute(0, 2, 1)
            y_res = y_res + torch.tanh(self.phys_gate) * yp

        if self.d_cal > 0 and aux is not None:
            y_res = y_res + self.cal_head(aux["y_cal"])

        return y_res + c_out + mu


# =============================================================================
# 探索路径二：WaveKAN-Mix
# =============================================================================
class ChebyKANLinear(nn.Module):
    """4 阶第一类切比雪夫多项式 KAN 映射层。"""

    def __init__(self, in_features: int, out_features: int, degree: int = 4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.degree = degree
        self.coeffs = nn.Parameter(
            torch.randn(out_features, in_features, degree + 1)
            * (1.0 / (in_features * (degree + 1)) ** 0.5)
        )
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = torch.tanh(x)
        cheby = [torch.ones_like(u), u]
        for _ in range(2, self.degree + 1):
            cheby.append(2.0 * u * cheby[-1] - cheby[-2])
        T = torch.stack(cheby, dim=-1)
        return torch.einsum("...ik,oik->...o", T, self.coeffs) + self.bias


class HaarDWT3Level(nn.Module):
    """3 级正交一维 Haar 小波分解。"""

    def __init__(self):
        super().__init__()
        self.s = 1.0 / math.sqrt(2.0)

    def _dwt1(self, x: torch.Tensor):
        x_even = x[:, :, 0::2]
        x_odd = x[:, :, 1::2]
        return (x_even + x_odd) * self.s, (x_even - x_odd) * self.s

    def forward(self, x: torch.Tensor):
        a1, d1 = self._dwt1(x)
        a2, d2 = self._dwt1(a1)
        a3, d3 = self._dwt1(a2)
        return a3, d3, d2, d1


class WaveKANMix(nn.Module):
    """探索路径二 (WaveKAN-Mix)：3 级 Haar 小波分解 + 切比雪夫多项式 KAN 层。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        degree: int = 4,
        d_sub: int = 32,
        dropout: float = 0.15,
        use_global_cycle: bool = True,
        d_cal: int = 0,
        d_phys: int = 0,
    ):
        super().__init__()
        assert seq_len % 8 == 0
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.use_global_cycle = use_global_cycle
        self.d_cal = d_cal
        self.d_phys = d_phys

        self.anchor = RobustChannelAnchor(seq_len, num_features)
        if self.use_global_cycle:
            self.cycle_bank = nn.Parameter(torch.zeros(24, num_features))

        self.dwt = HaarDWT3Level()
        l3, l2, l1 = seq_len // 8, seq_len // 4, seq_len // 2

        self.tau_d1 = nn.Parameter(torch.full((1, num_features, 1), -1.2))
        self.tau_d2 = nn.Parameter(torch.full((1, num_features, 1), -1.8))

        self.ch_mix_a3 = nn.Linear(num_features, num_features)
        self.ch_mix_d3 = nn.Linear(num_features, num_features)
        nn.init.zeros_(self.ch_mix_a3.weight)
        nn.init.zeros_(self.ch_mix_a3.bias)
        nn.init.zeros_(self.ch_mix_d3.weight)
        nn.init.zeros_(self.ch_mix_d3.bias)

        self.kan_a3 = nn.Sequential(ChebyKANLinear(l3, d_sub, degree=degree), nn.Dropout(dropout), nn.Linear(d_sub, pred_len))
        self.lin_a3 = nn.Linear(l3, pred_len)

        self.kan_d3 = nn.Sequential(ChebyKANLinear(l3, d_sub, degree=degree), nn.Dropout(dropout), nn.Linear(d_sub, pred_len))
        self.lin_d3 = nn.Linear(l3, pred_len)

        self.kan_d2 = nn.Sequential(ChebyKANLinear(l2, d_sub, degree=degree), nn.Dropout(dropout), nn.Linear(d_sub, pred_len))
        self.lin_d2 = nn.Linear(l2, pred_len)

        self.kan_d1 = nn.Sequential(nn.Linear(l1, d_sub), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_sub, pred_len))
        nn.init.zeros_(self.kan_d1[-1].weight)
        nn.init.zeros_(self.kan_d1[-1].bias)

        self.in_cycles = seq_len // 24
        self.out_cycles = pred_len // 24
        self.day_proj = nn.Linear(self.in_cycles, self.out_cycles)
        nn.init.constant_(self.day_proj.weight, 0.5 / self.in_cycles)
        nn.init.zeros_(self.day_proj.bias)

        s = torch.linspace(0.0, 1.0, pred_len).unsqueeze(-1)
        self.register_buffer("s_coord", s)
        self.scale_gate = nn.Sequential(nn.Linear(1, 24), nn.GELU(), nn.Linear(24, 4 * num_features))
        nn.init.zeros_(self.scale_gate[-1].weight)
        nn.init.zeros_(self.scale_gate[-1].bias)

        if d_cal > 0:
            self.cal_head = nn.Sequential(nn.Linear(d_cal, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, num_features))
            nn.init.zeros_(self.cal_head[-1].weight)
            nn.init.zeros_(self.cal_head[-1].bias)

    @staticmethod
    def _soft_shrink(x: torch.Tensor, tau_raw: torch.Tensor) -> torch.Tensor:
        tau = F.softplus(tau_raw)
        return torch.sign(x) * F.relu(torch.abs(x) - tau)

    def forward(self, x: torch.Tensor, aux=None) -> torch.Tensor:
        B, L, C = x.shape
        mu = self.anchor(x)
        xc = x - mu

        if self.use_global_cycle and aux is not None:
            c_in = self.cycle_bank[aux["hod_in"]]
            c_out = self.cycle_bank[aux["hod_out"]]
            xc = xc - c_in
        else:
            c_out = 0.0

        x_c = xc.permute(0, 2, 1).contiguous()
        a3, d3, d2, d1 = self.dwt(x_c)

        d1 = self._soft_shrink(d1, self.tau_d1)
        d2 = self._soft_shrink(d2, self.tau_d2)

        a3 = a3 + self.ch_mix_a3(a3.permute(0, 2, 1)).permute(0, 2, 1)
        d3 = d3 + self.ch_mix_d3(d3.permute(0, 2, 1)).permute(0, 2, 1)

        y_a3 = (self.lin_a3(a3) + 0.3 * self.kan_a3(a3)).permute(0, 2, 1)
        y_d3 = (self.lin_d3(d3) + 0.3 * self.kan_d3(d3)).permute(0, 2, 1)
        y_d2 = (self.lin_d2(d2) + 0.3 * self.kan_d2(d2)).permute(0, 2, 1)
        y_d1 = self.kan_d1(d1).permute(0, 2, 1)

        folded = x_c.view(B * C, self.in_cycles, 24)
        y_fold = self.day_proj(folded.transpose(1, 2)).transpose(1, 2).contiguous().view(B, C, self.pred_len).permute(0, 2, 1)

        g = 1.0 + 0.4 * torch.tanh(self.scale_gate(self.s_coord).view(1, self.pred_len, 4, C))
        y = g[:, :, 0, :] * y_a3 + g[:, :, 1, :] * y_d3 + g[:, :, 2, :] * y_d2 + g[:, :, 3, :] * y_d1 + y_fold + c_out

        if self.d_cal > 0 and aux is not None:
            y = y + self.cal_head(aux["y_cal"])

        return y + mu


# =============================================================================
# 探索路径三：SpecSSM-Net
# =============================================================================
class ModernTCNBlock(nn.Module):
    """大核深度可分离卷积 + 倒瓶颈前馈层。"""

    def __init__(self, num_features: int, kernel_size: int = 15, expand: int = 4, dropout: float = 0.15):
        super().__init__()
        self.dw_conv = nn.Conv1d(
            num_features, num_features, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=num_features,
        )
        self.norm = nn.LayerNorm(num_features)
        self.pw1 = nn.Linear(num_features, num_features * expand)
        self.pw2 = nn.Linear(num_features * expand, num_features)
        self.drop = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, x_c: torch.Tensor) -> torch.Tensor:
        h = self.dw_conv(x_c).permute(0, 2, 1)
        h = self.norm(h)
        h = self.pw2(self.drop(F.gelu(self.pw1(h)))).permute(0, 2, 1)
        return x_c + self.scale * self.drop(h)


class SpecSSMNet(nn.Module):
    """探索路径三 (SpecSSM-Net)：热容对角 SSM + 大核 ModernTCN + 294 参复数相位混合。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        state_dim: int = 16,
        dropout: float = 0.15,
        use_global_cycle: bool = True,
        d_cal: int = 0,
        d_phys: int = 0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.use_global_cycle = use_global_cycle
        self.d_cal = d_cal
        self.d_phys = d_phys

        self.anchor = RobustChannelAnchor(seq_len, num_features)
        if self.use_global_cycle:
            self.cycle_bank = nn.Parameter(torch.zeros(24, num_features))

        self.ssm1 = ThermalRCSSMLayer(seq_len, num_features, state_dim=state_dim, dropout=dropout)
        self.ssm2 = ThermalRCSSMLayer(seq_len, num_features, state_dim=state_dim, dropout=dropout)
        self.ssm_head = nn.Linear(seq_len, pred_len)
        nn.init.constant_(self.ssm_head.weight, 0.5 / seq_len)
        nn.init.zeros_(self.ssm_head.bias)

        self.tcn1 = ModernTCNBlock(num_features, kernel_size=9, expand=4, dropout=dropout)
        self.tcn2 = ModernTCNBlock(num_features, kernel_size=17, expand=4, dropout=dropout)
        self.tcn_head = nn.Linear(seq_len, pred_len)
        nn.init.zeros_(self.tcn_head.weight)
        nn.init.zeros_(self.tcn_head.bias)

        self.harmonic_bins = [4, 8, 12]
        self.w_re = nn.Parameter(torch.zeros(3, num_features, num_features))
        self.w_im = nn.Parameter(torch.zeros(3, num_features, num_features))
        self.in_cycles = seq_len // 24
        self.out_cycles = pred_len // 24
        self.day_proj = nn.Linear(self.in_cycles, self.out_cycles)
        nn.init.constant_(self.day_proj.weight, 0.5 / self.in_cycles)
        nn.init.zeros_(self.day_proj.bias)

        if d_cal > 0:
            self.cal_head = nn.Sequential(nn.Linear(d_cal, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, num_features))
            nn.init.zeros_(self.cal_head[-1].weight)
            nn.init.zeros_(self.cal_head[-1].bias)

    def sparsity_loss(self) -> torch.Tensor:
        off_mask = 1.0 - torch.eye(self.num_features, device=self.w_re.device)
        mag = torch.sqrt(self.w_re ** 2 + self.w_im ** 2 + 1e-8)
        return (mag * off_mask.unsqueeze(0)).mean()

    def forward(self, x: torch.Tensor, aux=None) -> torch.Tensor:
        B, L, C = x.shape
        mu = self.anchor(x)
        xc = x - mu

        if self.use_global_cycle and aux is not None:
            c_in = self.cycle_bank[aux["hod_in"]]
            c_out = self.cycle_bank[aux["hod_out"]]
            xc = xc - c_in
        else:
            c_out = 0.0

        Z = torch.fft.rfft(xc, dim=1)
        idx = self.harmonic_bins
        zs = Z[:, idx, :]
        zr, zi = zs.real, zs.imag
        dr = torch.einsum("kij,bkj->bki", self.w_re, zr) - torch.einsum("kij,bkj->bki", self.w_im, zi)
        di = torch.einsum("kij,bkj->bki", self.w_re, zi) + torch.einsum("kij,bkj->bki", self.w_im, zr)
        Z_mod = Z.clone()
        Z_mod[:, idx, :] = torch.complex(zr + dr, zi + di)
        x_enh = torch.fft.irfft(Z_mod, n=L, dim=1)

        x_c = x_enh.permute(0, 2, 1).contiguous()

        h_ssm = self.ssm2(self.ssm1(x_c))
        y_ssm = self.ssm_head(h_ssm).permute(0, 2, 1)

        h_tcn = self.tcn2(self.tcn1(x_c))
        y_tcn = self.tcn_head(h_tcn).permute(0, 2, 1)

        folded = x_c.view(B * C, self.in_cycles, 24)
        y_fold = self.day_proj(folded.transpose(1, 2)).transpose(1, 2).contiguous().view(B, C, self.pred_len).permute(0, 2, 1)

        y = y_ssm + y_tcn + y_fold + c_out
        if self.d_cal > 0 and aux is not None:
            y = y + self.cal_head(aux["y_cal"])

        return y + mu
