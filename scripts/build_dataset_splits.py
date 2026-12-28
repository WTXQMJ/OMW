"""生成并冻结 OMW v2.2 分布级数据集（Train500 / Val20 / Test30 + 多规模外推）及 S 曲线缓存。"""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.env_config import EnvConfig  # noqa: E402
from config.scenario_schema import ScenarioConfig, save_scenario_json  # noqa: E402
from env_wrappers.starvation_engine import compute_or_load_s_curve  # noqa: E402
from utils.scenario_generator import generate_parametric_scenario  # noqa: E402


def _generate_split(
    split_name: str,
    count: int,
    n_min: int,
    n_max: int,
    seed_base: int,
    out_dir: Path,
    cache_dir: Path,
    env_cfg: EnvConfig,
) -> List[Dict[str, object]]:
    """按随机规模与交期松紧度生成一组隔离算例并预计算 T_curve 缓存。"""
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_base)
    manifest: List[Dict[str, object]] = []

    for idx in range(count):
        target_n = int(rng.integers(n_min, n_max + 1))
        tightness = float(np.round(rng.uniform(0.90, 1.15), 3))
        sc_seed = int(seed_base + idx * 17 + 1)
        sc_name = f"{split_name}_{idx:04d}_n{target_n}"
        sc: ScenarioConfig = generate_parametric_scenario(
            target_n_items=target_n,
            name=sc_name,
            seed=sc_seed,
            deadline_tightness=tightness,
            exact_n=False,
        )
        json_path = split_dir / f"{sc_name}.json"
        save_scenario_json(sc, json_path)
        t_curve = compute_or_load_s_curve(sc, cfg=env_cfg, cache_dir=cache_dir)
        manifest.append(
            {
                "name": sc.name,
                "path": str(json_path.relative_to(out_dir)).replace("\\", "/"),
                "n_items": sc.n_items,
                "t_deadline": float(sc.t_deadline),
                "deadline_tightness": tightness,
                "s_curve_end_h": round(float(t_curve[-1]), 2),
            }
        )
        if (idx + 1) % 50 == 0 or (idx + 1) == count:
            print(f"[Splits] {split_name}: {idx + 1}/{count} done (last={sc.name}, N={sc.n_items})")
    return manifest


def _generate_ood_scales(
    scales: List[int],
    seed_base: int,
    out_dir: Path,
    cache_dir: Path,
    env_cfg: EnvConfig,
) -> List[Dict[str, object]]:
    """生成跨规模外推测试算例（60 / 100 / 150 块）并预计算 T_curve 缓存。"""
    split_dir = out_dir / "test_ood_scale"
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, object]] = []

    for idx, target_n in enumerate(scales):
        sc_seed = int(seed_base + idx * 101 + 7)
        sc_name = f"ood_scale_{target_n}"
        sc = generate_parametric_scenario(
            target_n_items=target_n,
            name=sc_name,
            seed=sc_seed,
            deadline_tightness=1.0,
            exact_n=False,
        )
        json_path = split_dir / f"{sc_name}.json"
        save_scenario_json(sc, json_path)
        t_curve = compute_or_load_s_curve(sc, cfg=env_cfg, cache_dir=cache_dir)
        manifest.append(
            {
                "name": sc.name,
                "path": str(json_path.relative_to(out_dir)).replace("\\", "/"),
                "n_items": sc.n_items,
                "t_deadline": float(sc.t_deadline),
                "s_curve_end_h": round(float(t_curve[-1]), 2),
            }
        )
        print(f"[Splits] test_ood_scale: {sc.name} (N={sc.n_items}, T_curve_end={t_curve[-1]:.1f}h)")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen Train/Val/Test scenario splits and S-curve caches.")
    parser.add_argument(
        "--out-dir",
        "--out_dir",
        dest="out_dir",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "scenarios" / "splits_v22"),
    )
    parser.add_argument("--train-count", type=int, default=500)
    parser.add_argument("--val-count", type=int, default=20)
    parser.add_argument("--test-id-count", type=int, default=30)
    parser.add_argument("--smoke", action="store_true", help="快速冒烟模式（10/4/4 算例）。")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "s_curve_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = EnvConfig(crane_billing_mode="s_curve")

    n_train = 10 if args.smoke else int(args.train_count)
    n_val = 4 if args.smoke else int(args.val_count)
    n_test = 4 if args.smoke else int(args.test_id_count)

    # 严格隔离随机种子段，确保 Train / Val / Test 零重叠
    summary = {
        "train_pool": _generate_split("train_pool", n_train, 20, 50, 100000, out_dir, cache_dir, env_cfg),
        "val_20": _generate_split("val_20", n_val, 20, 50, 200000, out_dir, cache_dir, env_cfg),
        "test_id_30": _generate_split("test_id_30", n_test, 20, 50, 300000, out_dir, cache_dir, env_cfg),
        "test_ood_scale": _generate_ood_scales([60, 100, 150], 400000, out_dir, cache_dir, env_cfg),
    }

    manifest_path = out_dir / "splits_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Splits] All done -> {manifest_path}")


if __name__ == "__main__":
    main()
