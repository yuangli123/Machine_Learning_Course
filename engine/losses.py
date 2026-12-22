"""
Loss Functions for Phase-1 and Phase-2 ETTh1 Forecasting:
  - DualDomainLoss: Time-domain MSE/Huber + Frequency-domain L1 (FreDF-inspired, ICLR 2025)
    + optional Patch-wise Structural Consistency Loss + off-diagonal sparsity regularization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualDomainLoss(nn.Module):
    def __init__(
        self,
        freq_weight: float = 0.15,
        sparse_weight: float = 1e-3,
        time_loss: str = "mse",       # "mse" or "huber"
        huber_delta: float = 1.0,
        patch_struct_weight: float = 0.0,
        patch_len: int = 24,
    ):
        super().__init__()
        self.freq_weight = freq_weight
        self.sparse_weight = sparse_weight
        self.time_loss = time_loss
        self.huber_delta = huber_delta
        self.patch_struct_weight = patch_struct_weight
        self.patch_len = patch_len
        self.mse = nn.MSELoss()

    def _patch_structural_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Patch-level mean + std + cosine shape consistency (inspired by PS-Loss, NeurIPS'24)
        B, O, C = pred.shape
        n_p = O // self.patch_len
        if n_p < 1:
            return torch.tensor(0.0, device=pred.device)
        p = pred[:, : n_p * self.patch_len, :].view(B, n_p, self.patch_len, C)
        t = target[:, : n_p * self.patch_len, :].view(B, n_p, self.patch_len, C)
        p_mean, t_mean = p.mean(dim=2), t.mean(dim=2)
        p_c, t_c = p - p_mean.unsqueeze(2), t - t_mean.unsqueeze(2)
        p_std = torch.sqrt(p_c.pow(2).mean(dim=2) + 1e-6)
        t_std = torch.sqrt(t_c.pow(2).mean(dim=2) + 1e-6)
        cos_sim = (p_c * t_c).sum(dim=2) / (
            torch.norm(p_c, dim=2) * torch.norm(t_c, dim=2) + 1e-6
        )
        return (
            F.mse_loss(p_mean, t_mean)
            + 0.5 * F.mse_loss(p_std, t_std)
            + 0.25 * (1.0 - cos_sim).mean()
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        model: nn.Module = None,
    ) -> torch.Tensor:
        if self.time_loss == "huber":
            loss_time = F.huber_loss(pred, target, delta=self.huber_delta)
        else:
            loss_time = self.mse(pred, target)

        if self.freq_weight > 0.0:
            pf = torch.fft.rfft(pred, dim=1, norm="ortho")
            tf = torch.fft.rfft(target, dim=1, norm="ortho")
            loss_freq = torch.abs(pf - tf).mean()
            loss = (1.0 - self.freq_weight) * loss_time + self.freq_weight * loss_freq
        else:
            loss = loss_time

        if self.patch_struct_weight > 0.0:
            loss = loss + self.patch_struct_weight * self._patch_structural_loss(pred, target)

        if self.sparse_weight > 0.0 and model is not None and hasattr(model, "sparsity_loss"):
            loss = loss + self.sparse_weight * model.sparsity_loss()

        return loss
