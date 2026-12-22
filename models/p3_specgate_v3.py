"""
论文第 4.3 节（问题三最终主模型与轻量化版）：SpecGate-Net v3 & v3-Lite
=====================================================================
收敛自第 4.2 节三条探索路径的纯非 Transformer 双流架构（对应论文图 3 与算法 1）：
  1. 前端：逐窗口去均值 + 全局 24h 日周期模板 Q24 + 294 参数复数谐波相位混合 + 高频软阈值降噪；
  2. 支路 A：16 组因果热容对角 SSM (ThermalRCSSMLayer) + 线性外推 + 零初始化 24h 折叠残差
     （仅保留前端与支路 A 即为 10.3K/33.7K 参数的 SpecGate-Net v3-Lite）；
  3. 支路 B：12x8h 段级多尺度卷积-SwiGLU 非线性残差混合器 + 低秩瓶颈头；
  4. 末端：步长自适应双流融合门控 g_A(t), g_B(t)，内置 get_interpretability_artifacts() 物理表征导出接口。
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import RMSNorm, SwiGLU
from .p3_explorations import ThermalRCSSMLayer


class SegmentConvSwiGLUBlock(nn.Module):
    """支路 B 非 Transformer 混合块：多尺度深度卷积 (k=3,5) + 零初始化跨通道残差 + SwiGLU。"""

    def __init__(self, d_model: int, num_features: int, d_ff: int, dropout: float = 0.2):
        super().__init__()
        self.norm_t = RMSNorm(d_model)
        self.dw3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dw5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.pw_t = nn.Linear(d_model, d_model)
        self.drop_t = nn.Dropout(dropout)

        self.norm_c = RMSNorm(d_model)
        self.ch_mix = nn.Linear(num_features, num_features)
        nn.init.zeros_(self.ch_mix.weight)
        nn.init.zeros_(self.ch_mix.bias)
        self.drop_c = nn.Dropout(dropout)

        self.norm_f = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, Ns, D = x.shape

        xt = self.norm_t(x).reshape(B * C, Ns, D).permute(0, 2, 1)
        ht = 0.5 * (self.dw3(xt) + self.dw5(xt))
        ht = self.pw_t(F.gelu(ht).permute(0, 2, 1)).view(B, C, Ns, D)
        x = x + self.drop_t(ht)

        xc = self.norm_c(x).permute(0, 2, 3, 1)
        hc = self.ch_mix(xc).permute(0, 3, 1, 2)
        x = x + self.drop_c(hc)

        x = x + self.ffn(self.norm_f(x))
        return x


class SpecGateNetV3(nn.Module):
    """问题三最终模型 (SpecGate-Net v3 / v3-Lite)。"""

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_features: int = 7,
        seg_len: int = 8,
        d_model: int = 128,
        num_blocks: int = 2,
        d_ff: int = 256,
        state_dim: int = 16,
        dropout: float = 0.25,
        use_global_cycle: bool = True,
        use_complex_cd: bool = True,
        use_ssm: bool = True,
        use_seg_mixer: bool = True,
        use_horizon_gate: bool = True,
        d_phys: int = 0,
    ):
        super().__init__()
        assert seq_len % seg_len == 0 and seq_len % 24 == 0 and pred_len % 24 == 0
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.seg_len = seg_len
        self.num_segs = seq_len // seg_len
        self.num_freq = seq_len // 2 + 1
        self.use_global_cycle = use_global_cycle
        self.use_complex_cd = use_complex_cd
        self.use_ssm = use_ssm
        self.use_seg_mixer = use_seg_mixer
        self.use_horizon_gate = use_horizon_gate
        self.d_phys = d_phys

        if self.use_global_cycle:
            self.cycle_bank = nn.Parameter(torch.zeros(24, num_features))

        self.harmonic_bins = [4, 8, 12]
        if self.use_complex_cd:
            self.w_re = nn.Parameter(torch.zeros(3, num_features, num_features))
            self.w_im = nn.Parameter(torch.zeros(3, num_features, num_features))
            self.mix_drop = nn.Dropout(0.15)

        hf_mask = torch.zeros(self.num_freq)
        hf_mask[13:] = 1.0
        self.register_buffer("hf_mask", hf_mask.view(1, -1, 1))
        self.high_tau_raw = nn.Parameter(torch.full((1, 1, num_features), -1.8))

        if self.use_ssm:
            self.ssm = ThermalRCSSMLayer(seq_len, num_features, state_dim=state_dim, dropout=0.15)
            # 保存初始热时间常数快照，便于训练后导出物理可解释性对照
            self.register_buffer("init_tau", (F.softplus(self.ssm.log_tau.detach()) + 0.5).clone())

        self.linear_base = nn.Linear(seq_len, pred_len)
        nn.init.constant_(self.linear_base.weight, 1.0 / seq_len)
        nn.init.zeros_(self.linear_base.bias)

        self.in_cycles = seq_len // 24
        self.out_cycles = pred_len // 24
        self.phase_conv = nn.Conv1d(
            self.in_cycles, self.in_cycles, kernel_size=5, padding=2,
            padding_mode="circular", groups=self.in_cycles,
        )
        self.day_proj = nn.Linear(self.in_cycles, self.out_cycles)
        if self.use_global_cycle:
            nn.init.zeros_(self.day_proj.weight)
        else:
            nn.init.constant_(self.day_proj.weight, 0.5 / self.in_cycles)
        nn.init.zeros_(self.day_proj.bias)

        if self.use_seg_mixer:
            self.seg_embed = nn.Sequential(
                nn.Linear(seg_len, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.seg_pos = nn.Parameter(torch.randn(1, 1, self.num_segs, d_model) * 0.02)
            self.seg_ch = nn.Parameter(torch.randn(1, num_features, 1, d_model) * 0.02)
            self.blocks = nn.ModuleList(
                [SegmentConvSwiGLUBlock(d_model, num_features, d_ff, dropout=dropout) for _ in range(num_blocks)]
            )
            self.seg_norm = RMSNorm(d_model)
            self.seg_drop = nn.Dropout(dropout)
            self.seg_head = nn.Sequential(
                nn.Linear(self.num_segs * d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, pred_len),
            )
            nn.init.zeros_(self.seg_head[-1].weight)
            nn.init.zeros_(self.seg_head[-1].bias)

        if self.d_phys > 0:
            self.phys_ch = nn.Linear(d_phys, num_features)
            self.phys_time = nn.Sequential(
                nn.Linear(seq_len, 16),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(16, pred_len),
            )
            nn.init.zeros_(self.phys_time[-1].weight)
            nn.init.zeros_(self.phys_time[-1].bias)

        if self.use_horizon_gate:
            s = torch.linspace(0.0, 1.0, pred_len).unsqueeze(-1)
            self.register_buffer("s_coord", s)
            self.gate_mlp = nn.Sequential(
                nn.Linear(1, 16),
                nn.GELU(),
                nn.Linear(16, 2 * num_features),
            )
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)

    def sparsity_loss(self) -> torch.Tensor:
        if not self.use_complex_cd:
            return torch.tensor(0.0, device=self.hf_mask.device)
        off_mask = 1.0 - torch.eye(self.num_features, device=self.w_re.device)
        mag = torch.sqrt(self.w_re ** 2 + self.w_im ** 2 + 1e-8)
        return (mag * off_mask.unsqueeze(0)).mean()

    @torch.no_grad()
    def get_interpretability_artifacts(self) -> Dict[str, torch.Tensor]:
        """导出论文图 5 所需的四类内部物理表征：Q24、复数耦合矩阵、双流门控权重与热容时间常数。"""
        out: Dict[str, torch.Tensor] = {}
        if self.use_global_cycle:
            out["Q24"] = self.cycle_bank.detach().cpu()
        if self.use_complex_cd:
            eye = torch.eye(self.num_features, device=self.w_re.device)
            W = torch.complex(eye.unsqueeze(0) + self.w_re, self.w_im).detach().cpu()
            out["W_harm_mag"] = torch.abs(W)
            out["W_harm_phase_rad"] = torch.angle(W)
            out["W_harm_off_mag"] = torch.sqrt(self.w_re ** 2 + self.w_im ** 2).detach().cpu()
            out["W_harm_off_phase_rad"] = torch.atan2(self.w_im, self.w_re).detach().cpu()
        if self.use_ssm:
            out["init_tau"] = self.init_tau.detach().cpu()
            out["learned_tau"] = (F.softplus(self.ssm.log_tau) + 0.5).detach().cpu()
        if self.use_horizon_gate:
            raw = self.gate_mlp(self.s_coord).view(self.pred_len, 2, self.num_features)
            out["g_A"] = (1.0 + 0.35 * torch.tanh(raw[:, 0, :])).detach().cpu()
            out["g_B"] = (1.0 + 0.35 * torch.tanh(raw[:, 1, :])).detach().cpu()
        return out

    def forward(self, x: torch.Tensor, aux=None) -> torch.Tensor:
        B, L, C = x.shape

        # 1. 去均值与全局 24h 日周期剥离
        mean = x.mean(dim=1, keepdim=True).detach()
        xc = x - mean
        if self.use_global_cycle and aux is not None:
            c_in = self.cycle_bank[aux["hod_in"]]
            c_out = self.cycle_bank[aux["hod_out"]]
            xc = xc - c_in
        else:
            c_out = 0.0

        # 2. 频域复数相位混合与高频软阈值降噪
        Z = torch.fft.rfft(xc, dim=1)
        Z_mod = Z.clone()
        if self.use_complex_cd:
            idx = self.harmonic_bins
            zs = Z[:, idx, :]
            zr, zi = zs.real, zs.imag
            dr = torch.einsum("kij,bkj->bki", self.w_re, zr) - torch.einsum("kij,bkj->bki", self.w_im, zi)
            di = torch.einsum("kij,bkj->bki", self.w_re, zi) + torch.einsum("kij,bkj->bki", self.w_im, zr)
            Z_mod[:, idx, :] = torch.complex(zr + self.mix_drop(dr), zi + self.mix_drop(di))

        tau = F.softplus(self.high_tau_raw)
        Z_hf = Z_mod * self.hf_mask
        mag = torch.abs(Z_hf)
        Z_hf_clean = Z_hf * (F.relu(mag - tau) / (mag + 1e-6))
        Z_clean = Z_mod * (1.0 - self.hf_mask) + Z_hf_clean
        x_spec = torch.fft.irfft(Z_clean, n=L, dim=1)

        x_c = x_spec.permute(0, 2, 1).contiguous()

        # 3A. 支路 A：热容对角因果 SSM + 线性外推 + 零初始化 24h 折叠残差
        h_ssm = self.ssm(x_c) if self.use_ssm else x_c
        y_lin = self.linear_base(h_ssm).permute(0, 2, 1)

        folded = x_c.view(B * C, self.in_cycles, 24)
        ref = folded + F.gelu(self.phase_conv(folded))
        y_fold = (
            self.day_proj(ref.transpose(1, 2))
            .transpose(1, 2)
            .contiguous()
            .view(B, C, self.pred_len)
            .permute(0, 2, 1)
        )
        y_stream_a = y_lin + y_fold

        # 3B. 支路 B：段级卷积-SwiGLU 非线性残差支路（v3-Lite 跳过）
        if self.use_seg_mixer:
            segs = h_ssm.view(B, C, self.num_segs, self.seg_len)
            h = self.seg_embed(segs) + self.seg_pos + self.seg_ch
            for blk in self.blocks:
                h = blk(h)
            h = self.seg_drop(self.seg_norm(h).reshape(B * C, -1))
            y_stream_b = self.seg_head(h).view(B, C, self.pred_len).permute(0, 2, 1)
        else:
            y_stream_b = 0.0

        # 4. 步长门控融合与基线还原
        if self.use_horizon_gate:
            raw = self.gate_mlp(self.s_coord).view(1, self.pred_len, 2, C)
            ga = 1.0 + 0.35 * torch.tanh(raw[:, :, 0, :])
            gb = 1.0 + 0.35 * torch.tanh(raw[:, :, 1, :])
            y = ga * y_stream_a + gb * y_stream_b
        else:
            y = y_stream_a + y_stream_b

        if self.d_phys > 0 and aux is not None:
            xp = aux["x_phys"]
            xp = xp - xp.mean(dim=1, keepdim=True).detach()
            y = y + self.phys_time(self.phys_ch(xp).permute(0, 2, 1)).permute(0, 2, 1)

        return y + c_out + mean


# 向后兼容别名
SpecGateNetPro = SpecGateNetV3
