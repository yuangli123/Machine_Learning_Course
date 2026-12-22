"""
论文第 4.1 节（问题三基准模型与消融基座）：SpecGate-Net v1
===========================================================
面向 ETTh1 三频带物理规律设计的纯非 Transformer 频谱门控基准网络：
  1. 逐窗口去均值 (norm_mode='center')，同时支持 'none'/'revin' 消融开关；
  2. rFFT 正交三频带拆分：低频趋势 (k in {0,1,2})、昼夜周期 (k in {3..12})、高频波动 (k >= 13)；
  3. 仅在 24h/12h/8h 三个关键频点 H={4,8,12} 施加 294 参数复数相位混合矩阵 W_k = I + A_k + j B_k；
  4. 24h 环形卷积折叠外推 + 高频软阈值降噪 + 步长自适应三频带门控融合。
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpecGateNet(nn.Module):
    """问题三基准模型 (SpecGate-Net v1)，内置全部 6 组消融开关与物理参数导出接口。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        low_cut: int = 3,
        mid_cut: int = 13,
        dropout: float = 0.15,
        norm_mode: str = "center",
        use_low_ac_cd: bool = True,
        use_complex_cd: bool = True,
        use_high_denoise: bool = True,
        use_horizon_gate: bool = True,
    ):
        super().__init__()
        assert seq_len % 24 == 0 and pred_len % 24 == 0
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.low_cut = low_cut
        self.mid_cut = mid_cut
        self.num_freq = seq_len // 2 + 1
        self.norm_mode = norm_mode
        self.use_low_ac_cd = use_low_ac_cd
        self.use_complex_cd = use_complex_cd
        self.use_high_denoise = use_high_denoise
        self.use_horizon_gate = use_horizon_gate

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
            self.in_cycles,
            self.in_cycles,
            kernel_size=5,
            padding=2,
            padding_mode="circular",
            groups=self.in_cycles,
        )
        self.phase_drop = nn.Dropout(dropout)
        self.day_proj = nn.Linear(self.in_cycles, self.out_cycles)
        nn.init.constant_(self.day_proj.weight, 1.0 / self.in_cycles)
        nn.init.zeros_(self.day_proj.bias)

        self.mid_res_proj = nn.Linear(seq_len, pred_len)
        nn.init.zeros_(self.mid_res_proj.weight)
        nn.init.zeros_(self.mid_res_proj.bias)

        self.high_tau_raw = nn.Parameter(torch.full((1, 1, num_features), -1.5))
        self.hf_dw1 = nn.Conv1d(
            num_features, num_features, kernel_size=3, padding=1, dilation=1, groups=num_features
        )
        self.hf_dw2 = nn.Conv1d(
            num_features, num_features, kernel_size=3, padding=2, dilation=2, groups=num_features
        )
        self.hf_drop = nn.Dropout(dropout)
        self.hf_ch_res = nn.Parameter(torch.zeros(num_features, num_features))
        self.hf_proj = nn.Linear(seq_len, pred_len)
        nn.init.zeros_(self.hf_proj.weight)
        nn.init.zeros_(self.hf_proj.bias)

        if self.use_horizon_gate:
            s = torch.linspace(0.0, 1.0, pred_len).unsqueeze(-1)
            self.register_buffer("s_coord", s)
            self.gate_mlp = nn.Sequential(
                nn.Linear(1, 16),
                nn.GELU(),
                nn.Linear(16, 3 * num_features),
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

    def _compute_horizon_gates(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.gate_mlp(self.s_coord).view(1, self.pred_len, 3, self.num_features)
        g_low = 1.0 + 0.4 * torch.tanh(raw[:, :, 0, :])
        g_mid = 1.0 + 0.4 * torch.tanh(raw[:, :, 1, :])
        g_high = self.hf_prior * (2.0 * torch.sigmoid(raw[:, :, 2, :]))
        return g_low, g_mid, g_high

    @torch.no_grad()
    def get_interpretability_artifacts(self) -> Dict[str, torch.Tensor]:
        out = {}
        eye = torch.eye(self.num_features, device=self.low_mask.device)
        if self.use_complex_cd:
            W_re = eye.unsqueeze(0) + self.w_re
            W_im = self.w_im
            W = torch.complex(W_re, W_im).detach().cpu()
            out["W_harm_real"] = W.real
            out["W_harm_imag"] = W.imag
            out["W_harm_mag"] = torch.abs(W)
            out["W_harm_phase_rad"] = torch.angle(W)
            out["W_harm_off_mag"] = torch.sqrt(self.w_re ** 2 + self.w_im ** 2).detach().cpu()
            out["W_harm_off_phase_rad"] = torch.atan2(self.w_im, self.w_re).detach().cpu()
        if self.use_low_ac_cd:
            out["W_low_ac"] = (eye + self.low_ac_mixer.weight).detach().cpu()
        out["high_tau"] = F.softplus(self.high_tau_raw).detach().cpu().squeeze()
        out["hf_channel_gate"] = (eye + self.hf_ch_res).detach().cpu()
        if self.use_horizon_gate:
            g_low, g_mid, g_high = self._compute_horizon_gates()
            out["g_low"] = g_low.detach().cpu().squeeze(0)
            out["g_mid"] = g_mid.detach().cpu().squeeze(0)
            out["g_high"] = g_high.detach().cpu().squeeze(0)
        return out

    def _normalize_dc(self, x: torch.Tensor):
        if self.norm_mode == "none":
            mean = torch.zeros(x.size(0), 1, x.size(2), device=x.device, dtype=x.dtype)
            std = torch.ones_like(mean)
            return x, mean, std
        mean = x.mean(dim=1, keepdim=True).detach()
        if self.norm_mode == "center":
            std = torch.ones_like(mean)
        elif self.norm_mode == "revin":
            std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        else:
            raise ValueError(f"Unknown norm_mode: {self.norm_mode}")
        return (x - mean) / std, mean, std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        x_norm, mean, std = self._normalize_dc(x)

        Z = torch.fft.rfft(x_norm, dim=1)
        Z_low = Z * self.low_mask
        Z_mid = Z * self.mid_mask

        if self.use_complex_cd:
            idx = self.harmonic_bins
            z_sel = Z[:, idx, :]
            zr, zi = z_sel.real, z_sel.imag
            dr = (
                torch.einsum("kij,bkj->bki", self.w_re, zr)
                - torch.einsum("kij,bkj->bki", self.w_im, zi)
            )
            di = (
                torch.einsum("kij,bkj->bki", self.w_re, zi)
                + torch.einsum("kij,bkj->bki", self.w_im, zr)
            )
            dr = self.mix_drop(dr)
            di = self.mix_drop(di)
            Z_mid = Z_mid.clone()
            Z_mid[:, idx, :] = torch.complex(zr + dr, zi + di)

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
        refined = folded + self.phase_drop(F.gelu(self.phase_conv(folded)))
        y_fold = (
            self.day_proj(refined.transpose(1, 2))
            .transpose(1, 2)
            .contiguous()
            .view(B, C, self.pred_len)
        )
        y_mid = (y_fold + self.mid_res_proj(xm)).permute(0, 2, 1)

        xh = x_high.permute(0, 2, 1)
        hc = 0.5 * (self.hf_dw1(xh) + self.hf_dw2(xh))
        xh_ref = xh + self.hf_drop(F.gelu(hc))
        if self.use_high_denoise:
            xh_ref = xh_ref + torch.einsum("ij,bjl->bil", self.hf_ch_res, xh_ref)
        y_high = self.hf_proj(xh_ref).permute(0, 2, 1)

        if self.use_horizon_gate:
            g_low, g_mid, g_high = self._compute_horizon_gates()
            y_norm = g_low * y_low + g_mid * y_mid + g_high * y_high
        else:
            y_norm = y_low + y_mid + y_high

        return y_norm * std + mean


# 论文规范别名 (Problem 3 Baseline: SpecGate-Net v1)
SpecGateNetV1 = SpecGateNet
