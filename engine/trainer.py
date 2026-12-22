"""
Unified Training, Evaluation, Timing, Model-EMA, and Multi-Seed Aggregation Engine.
Supports both Phase-1 pure (x, y) models and Phase-2 feature-enriched (x, y, aux) models.
"""

import copy
import inspect
import math
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from data.dataset import TARGET_IDX, create_dataloaders
from engine.losses import DualDomainLoss


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _model_accepts_aux(model: nn.Module) -> bool:
    sig = inspect.signature(model.forward)
    return len(sig.parameters) >= 2


def _move_aux(aux: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in aux.items()}


class ModelEMA:
    """Exponential Moving Average of model parameters for smooth generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    device: torch.device,
    scaler=None,
    return_preds: bool = False,
) -> Dict:
    model.eval()
    accepts_aux = _model_accepts_aux(model)
    preds_list, trues_list = [], []
    t0 = time.perf_counter()
    for batch in loader:
        if len(batch) == 3:
            x, y, aux = batch
            x = x.to(device, non_blocking=True)
            out = model(x, _move_aux(aux, device)) if accepts_aux else model(x)
        else:
            x, y = batch
            x = x.to(device, non_blocking=True)
            out = model(x)
        preds_list.append(out.cpu().numpy())
        trues_list.append(y.numpy())
    infer_time = time.perf_counter() - t0

    preds = np.concatenate(preds_list, axis=0)  # [N, O, 7]
    trues = np.concatenate(trues_list, axis=0)  # [N, O, 7]

    diff = preds - trues
    mse_all = float(np.mean(diff ** 2))
    mae_all = float(np.mean(np.abs(diff)))
    per_ch_mse = np.mean(diff ** 2, axis=(0, 1)).tolist()

    diff_ot = diff[:, :, TARGET_IDX]
    mse_ot_std = float(np.mean(diff_ot ** 2))
    mae_ot_std = float(np.mean(np.abs(diff_ot)))
    horizon_mse = np.mean(diff ** 2, axis=(0, 2))

    metrics = {
        "mse": mse_all,
        "mae": mae_all,
        "per_ch_mse": per_ch_mse,
        "ot_mse_std": mse_ot_std,
        "ot_mae_std": mae_ot_std,
        "infer_time_s": float(infer_time),
        "horizon_mse": horizon_mse.tolist(),
    }

    if scaler is not None:
        ot_std = float(scaler.std[TARGET_IDX])
        diff_ot_phys = diff_ot * ot_std
        metrics["ot_mse_phys"] = float(np.mean(diff_ot_phys ** 2))
        metrics["ot_mae_phys"] = float(np.mean(np.abs(diff_ot_phys)))
        metrics["ot_rmse_phys"] = float(np.sqrt(metrics["ot_mse_phys"]))

    if return_preds:
        metrics["preds"] = preds
        metrics["trues"] = trues

    return metrics


def train_single_run(
    model_fn: Callable[[], nn.Module],
    data_dir: str,
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 32,
    epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    seed: int = 42,
    use_dual_loss: bool = False,
    freq_weight: float = 0.15,
    sparse_weight: float = 1e-3,
    time_loss: str = "mse",
    patch_struct_weight: float = 0.0,
    return_aux: bool = False,
    cal_groups: Optional[List[str]] = None,
    phys_groups: Optional[List[str]] = None,
    warmup_epochs: int = 0,
    ema_decay: float = 0.0,
    save_pred_path: Optional[Path] = None,
    save_artifact_path: Optional[Path] = None,
    verbose: bool = False,
) -> Dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = create_dataloaders(
        data_dir=data_dir,
        seq_len=seq_len,
        pred_len=pred_len,
        batch_size=batch_size,
        seed=seed,
        return_aux=return_aux,
        cal_groups=cal_groups,
        phys_groups=phys_groups,
    )
    train_loader = bundle["train_loader"]
    val_loader = bundle["val_loader"]
    test_loader = bundle["test_loader"]
    scaler = bundle["scaler"]

    model = model_fn().to(device)
    accepts_aux = _model_accepts_aux(model)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(ep_idx: int) -> float:
        if warmup_epochs > 0 and ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    if use_dual_loss or time_loss != "mse" or patch_struct_weight > 0.0:
        criterion = DualDomainLoss(
            freq_weight=freq_weight if use_dual_loss else 0.0,
            sparse_weight=sparse_weight if use_dual_loss else 0.0,
            time_loss=time_loss,
            patch_struct_weight=patch_struct_weight,
        )
        pass_model_to_crit = True
    else:
        criterion = nn.MSELoss()
        pass_model_to_crit = False

    best_val_mse = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    epoch_times = []
    train_losses = []
    val_mses = []

    t_train_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            if len(batch) == 3:
                x, y, aux = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                aux_dev = _move_aux(aux, device) if accepts_aux else None
            else:
                x, y = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                aux_dev = None

            optimizer.zero_grad(set_to_none=True)
            pred = model(x, aux_dev) if (accepts_aux and aux_dev is not None) else model(x)
            loss = criterion(pred, y, model) if pass_model_to_crit else criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        ep_time = time.perf_counter() - t_ep
        epoch_times.append(ep_time)
        tr_loss = running_loss / max(n_batches, 1)
        train_losses.append(tr_loss)

        eval_net = ema.shadow if ema is not None else model
        val_metrics = evaluate_model(eval_net, val_loader, device)
        val_mse = val_metrics["mse"]
        val_mses.append(val_mse)

        if verbose and (ep == 1 or ep % 5 == 0 or val_mse < best_val_mse):
            print(
                f"    [seed={seed}] Ep {ep:02d}/{epochs} | tr_loss={tr_loss:.4f} "
                f"| val_mse={val_mse:.4f} | val_mae={val_metrics['mae']:.4f} | {ep_time:.2f}s",
                flush=True,
            )

        if val_mse < best_val_mse - 1e-5:
            best_val_mse = val_mse
            best_epoch = ep
            best_state = copy.deepcopy(eval_net.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    total_train_time = time.perf_counter() - t_train_start
    model.load_state_dict(best_state)

    test_metrics = evaluate_model(
        model,
        test_loader,
        device,
        scaler=scaler,
        return_preds=(save_pred_path is not None),
    )

    if save_pred_path is not None:
        save_pred_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_pred_path,
            preds_ot=test_metrics["preds"][:, :, TARGET_IDX].astype(np.float32),
            trues_ot=test_metrics["trues"][:, :, TARGET_IDX].astype(np.float32),
            ot_mean=np.array([scaler.mean[TARGET_IDX]], dtype=np.float32),
            ot_std=np.array([scaler.std[TARGET_IDX]], dtype=np.float32),
        )
        del test_metrics["preds"]
        del test_metrics["trues"]

    if save_artifact_path is not None and hasattr(model, "get_interpretability_artifacts"):
        save_artifact_path.parent.mkdir(parents=True, exist_ok=True)
        arts = model.get_interpretability_artifacts()
        np.savez_compressed(
            save_artifact_path, **{k: v.numpy() for k, v in arts.items()}
        )

    return {
        "seed": seed,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_val_mse": float(best_val_mse),
        "test_mse": test_metrics["mse"],
        "test_mae": test_metrics["mae"],
        "per_ch_mse": test_metrics["per_ch_mse"],
        "test_ot_mse_std": test_metrics["ot_mse_std"],
        "test_ot_mae_std": test_metrics["ot_mae_std"],
        "test_ot_mse_phys": test_metrics["ot_mse_phys"],
        "test_ot_mae_phys": test_metrics["ot_mae_phys"],
        "test_ot_rmse_phys": test_metrics["ot_rmse_phys"],
        "avg_epoch_time_s": float(np.mean(epoch_times)),
        "total_train_time_s": float(total_train_time),
        "infer_time_s": test_metrics["infer_time_s"],
        "horizon_mse": test_metrics["horizon_mse"],
        "train_losses": train_losses,
        "val_mses": val_mses,
    }


def aggregate_runs(runs: List[Dict]) -> Dict:
    keys = [
        "test_mse",
        "test_mae",
        "test_ot_mse_std",
        "test_ot_mae_std",
        "test_ot_mse_phys",
        "test_ot_mae_phys",
        "test_ot_rmse_phys",
        "best_val_mse",
        "avg_epoch_time_s",
        "total_train_time_s",
        "infer_time_s",
    ]
    summary = {
        "n_runs": len(runs),
        "params": runs[0]["params"],
        "seeds": [r["seed"] for r in runs],
    }
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    ch_arr = np.array([r["per_ch_mse"] for r in runs], dtype=np.float64)
    summary["per_ch_mse_mean"] = np.mean(ch_arr, axis=0).tolist()
    h_curves = np.array([r["horizon_mse"] for r in runs], dtype=np.float64)
    summary["horizon_mse_mean"] = np.mean(h_curves, axis=0).tolist()
    summary["runs"] = [
        {k: v for k, v in r.items() if k not in ("horizon_mse",)} for r in runs
    ]
    return summary
