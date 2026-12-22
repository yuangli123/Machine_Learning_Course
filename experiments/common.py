"""
实验公共工具与路径配置 (Shared Experiment Utilities)
====================================================
统一管理项目路径、5 组固定随机种子、结果 JSON 读写与规范化表格输出。
所有实验脚本均复用同一套训练引擎 (engine.trainer.train_single_run) 与已保存的
Project/results/ 实验日志，保证论文数据与代码 100% 一致。
"""

import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = (
    PROJECT_ROOT / "data" / "etth1"
    if (PROJECT_ROOT / "data" / "etth1" / "train_set.csv").exists()
    else PROJECT_ROOT.parent
)
RESULTS_DIR = PROJECT_ROOT / "results"
PHASE2_DIR = RESULTS_DIR / "phase2"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.trainer import aggregate_runs, train_single_run  # noqa: E402

COLS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
FIVE_SEEDS = [42, 1024, 2025, 2026, 3407]
HORIZONS = [96, 336]

# 经第 1.4 节特征筛选验证的辅助特征配置
BEST_CAL_GROUPS = ["cal_hod"]
BEST_PHYS_GROUPS = ["load_diff"]
CAL_DIMS = {"cal_hod": 4, "cal_dow": 3, "cal_month": 2}
PHYS_DIMS = {"apparent_power": 3, "load_diff": 2, "thermal_ema": 2, "causal_dyn": 3}


def load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 100_000:
        return f"{n / 1e3:.1f}K"
    if n >= 10_000:
        return f"{n / 1e3:.1f}K"
    return f"{n:,d}"


def run_specs(
    title: str,
    specs_fn,
    horizons: Iterable[int],
    seeds: List[int],
    save_file: Path,
    pred_dir: Optional[Path] = None,
    artifact_dir: Optional[Path] = None,
    artifact_models: Optional[set] = None,
) -> Dict:
    """按统一协议运行给定模型规格集合，并在每个模型完成后增量写入 JSON。"""
    all_results = load_json(save_file)
    artifact_models = artifact_models or set()

    for O in horizons:
        O_key = str(O)
        all_results.setdefault(O_key, {})
        specs = specs_fn(O)
        print(f"\n{'=' * 98}", flush=True)
        print(f"  [{title}] ETTh1 I=96 -> O={O} | Seeds={seeds}", flush=True)
        print(f"{'=' * 98}", flush=True)

        for name, cfg in specs.items():
            runs = []
            for idx, seed in enumerate(seeds):
                pred_path = (
                    pred_dir / f"{name}_O{O}_seed{seed}.npz"
                    if (pred_dir is not None and idx == 0)
                    else None
                )
                art_path = (
                    artifact_dir / f"{name}_O{O}_seed{seed}.npz"
                    if (artifact_dir is not None and idx == 0 and name in artifact_models)
                    else None
                )
                r = train_single_run(
                    model_fn=cfg["builder"],
                    data_dir=str(DATA_ROOT),
                    seq_len=96,
                    pred_len=O,
                    batch_size=cfg.get("batch_size", 32),
                    epochs=cfg.get("epochs", 30),
                    lr=cfg.get("lr", 1e-3),
                    weight_decay=cfg.get("weight_decay", 1e-4),
                    patience=cfg.get("patience", 7),
                    seed=seed,
                    use_dual_loss=cfg.get("use_dual_loss", False),
                    freq_weight=cfg.get("freq_weight", 0.0),
                    sparse_weight=cfg.get("sparse_weight", 0.0),
                    time_loss=cfg.get("time_loss", "mse"),
                    patch_struct_weight=cfg.get("patch_struct_weight", 0.0),
                    return_aux=cfg.get("return_aux", False),
                    cal_groups=cfg.get("cal_groups", []),
                    phys_groups=cfg.get("phys_groups", []),
                    warmup_epochs=cfg.get("warmup_epochs", 0),
                    ema_decay=cfg.get("ema_decay", 0.0),
                    save_pred_path=pred_path,
                    save_artifact_path=art_path,
                    verbose=False,
                )
                runs.append(r)

            agg = aggregate_runs(runs)
            all_results[O_key][name] = agg
            print(
                f"  {name:<24s} | Params={agg['params']:>9,d} "
                f"| MSE={agg['test_mse_mean']:.4f}±{agg['test_mse_std']:.4f} "
                f"| MAE={agg['test_mae_mean']:.4f}±{agg['test_mae_std']:.4f} "
                f"| OT={agg['test_ot_mae_phys_mean']:.2f}±{agg['test_ot_mae_phys_std']:.2f}°C "
                f"| {agg['avg_epoch_time_s_mean']:.2f}s/ep",
                flush=True,
            )
            save_json(save_file, all_results)

    print(f"\nSaved results to: {save_file}", flush=True)
    return all_results


def print_metric_table(title: str, rows: List[Tuple[str, Dict, Dict]]) -> None:
    """按论文三线表格式打印短程 (O=96) 与长程 (O=336) 汇总结果。"""
    print(f"\n{'=' * 108}")
    print(f"  {title}")
    print(f"{'=' * 108}")
    print(
        f"  {'模型名称':<24s} | {'参数量(96/336)':<15s} | {'O=96 MSE':<17s} | {'O=96 MAE':<17s} "
        f"| {'O=336 MSE':<17s} | {'O=336 MAE':<17s} | {'O=336 OT MAE'}"
    )
    print(f"  {'-' * 104}")
    for display_name, r96, r336 in rows:
        p_str = f"{fmt_params(r96['params'])} / {fmt_params(r336['params'])}"
        m96 = f"{r96['test_mse_mean']:.4f}±{r96['test_mse_std']:.4f}"
        a96 = f"{r96['test_mae_mean']:.4f}±{r96['test_mae_std']:.4f}"
        m336 = f"{r336['test_mse_mean']:.4f}±{r336['test_mse_std']:.4f}"
        a336 = f"{r336['test_mae_mean']:.4f}±{r336['test_mae_std']:.4f}"
        ot336 = f"{r336['test_ot_mae_phys_mean']:.2f}±{r336['test_ot_mae_phys_std']:.2f}°C"
        print(f"  {display_name:<24s} | {p_str:<15s} | {m96:<17s} | {a96:<17s} | {m336:<17s} | {a336:<17s} | {ot336}")
    print(f"{'=' * 108}\n")
