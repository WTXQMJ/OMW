"""多规模零样本推理冒烟门禁：验证各已注册 MARL 算法在 26 块极速训练后可零报错加载并在 ~60 块上确定性推理。"""

import argparse
from pathlib import Path
import shutil
from typing import List

from algo.registry import create_trainer, list_algos, load_policy
from config.env_config import EnvConfig, PROJECT_ROOT
from config.scenario_schema import apply_scenario_cost_rates, load_scenario_json
from config.train_config import TrainConfig
from env_wrappers.omw_aec_env import OMWAECEnv
from eval_runner import evaluate_policy


SMOKE_OUT_DIR: Path = PROJECT_ROOT / "results" / "_smoke_tmp" / "multiscale_zeroshot"
SCENARIO_26_PATH: Path = PROJECT_ROOT / "configs" / "scenarios" / "base_26.json"
SCENARIO_60_PATH: Path = PROJECT_ROOT / "configs" / "scenarios" / "scale_60.json"


def _run_single_algo_zeroshot(
    algo: str,
    out_dir: Path,
    obs_mode: str = "mode_b",
    use_pointer_head: bool = True,
) -> None:
    """对指定算法执行 base_26 极速训练 -> 检查点重载 -> scale_60 零样本确定性推理门禁。"""
    sc_26 = load_scenario_json(SCENARIO_26_PATH)
    sc_60 = load_scenario_json(SCENARIO_60_PATH)
    env_cfg_26 = apply_scenario_cost_rates(EnvConfig(), sc_26)
    env_cfg_60 = apply_scenario_cost_rates(EnvConfig(), sc_60)

    train_cfg = TrainConfig(
        actor_arch="shared_scorer" if use_pointer_head else "mlp",
        use_pointer_head=use_pointer_head,
        obs_mode=obs_mode,
        rollout_episodes=2,
        total_episodes=2,
        off_policy_updates_per_episode=2,
        off_policy_warmup_episodes=1,
        ppo_epochs=2,
        eval_interval=2,
        eval_episodes=1,
        save_interval=2,
        seed=0,
        algo_name=algo,
        scenario_name=sc_26.name,
    )
    train_cfg.algo_name = train_cfg.resolve_algo_name(algo)
    train_cfg.run_name = f"smoke_{train_cfg.algo_name}"

    probe_env = OMWAECEnv(
        scenario=sc_26, cfg=env_cfg_26, obs_mode=obs_mode, sync_scenario_cfg=False
    )
    trainer = create_trainer(
        name=algo,
        env_cfg=env_cfg_26,
        train_cfg=train_cfg,
        obs_spec=probe_env.obs_spec,
    )
    fit_res = trainer.fit(
        scenario=sc_26,
        results_dir=out_dir,
        write_csv=False,
        auto_plot=False,
    )
    ckpt_path = Path(fit_res["best_ckpt"])
    assert ckpt_path.exists(), f"[{algo}] 检查点未生成: {ckpt_path}"

    # 使用注册中心工厂重载策略，验证 26 -> ~60 块零样本确定性推理与 Post-Eval Gate 账本守恒
    reloaded_policy = load_policy(name=algo, ckpt_path=ckpt_path)
    summary_60 = evaluate_policy(
        policy=reloaded_policy,
        scenario=sc_60,
        env_cfg=env_cfg_60,
        seeds=[0],
        policy_name=f"{train_cfg.algo_name}_zs60",
        scenario_name=sc_60.name,
        checkpoint_path=str(ckpt_path),
        write_csv=False,
        algo_name=train_cfg.algo_name,
        eval_mode="zeroshot_smoke",
        results_dir=out_dir,
        obs_mode=obs_mode,
    )
    assert summary_60["mean_tpc"] > 0.0, f"[{algo}] scale_60 推理 TPC 异常: {summary_60}"
    print(
        f"[PASS] {train_cfg.algo_name}: 26-item fit -> {sc_60.name} (N={sc_60.n_items}) "
        f"zero-shot TPC={summary_60['mean_tpc']:.2f}, "
        f"makespan={summary_60['mean_makespan_h']:.1f}h"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot 26->60 item smoke gate for registered MARL algorithms."
    )
    parser.add_argument(
        "--algos",
        type=str,
        nargs="+",
        default=["mappo", "ippo", "happo"],
        help="待验证的已注册算法列表。",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="保留 results/_smoke_tmp/multiscale_zeroshot 临时输出目录。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registered = set(list_algos())
    target_algos: List[str] = list(args.algos)
    for algo in target_algos:
        if algo not in registered:
            raise ValueError(
                f"Algorithm '{algo}' not registered. Available: {sorted(registered)}"
            )

    if SMOKE_OUT_DIR.exists():
        shutil.rmtree(SMOKE_OUT_DIR)
    SMOKE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        for algo in target_algos:
            _run_single_algo_zeroshot(algo=algo, out_dir=SMOKE_OUT_DIR)

        # 若包含 mappo，额外覆盖 mode_a 中间插入与 w/o Pointer 消融跨规模零样本门禁
        if "mappo" in target_algos:
            _run_single_algo_zeroshot(
                algo="mappo", out_dir=SMOKE_OUT_DIR, obs_mode="mode_a"
            )
            _run_single_algo_zeroshot(
                algo="mappo", out_dir=SMOKE_OUT_DIR, use_pointer_head=False
            )
        print(
            f"[test_multiscale_zeroshot] ALL PASSED for algos={target_algos} "
            f"(output isolated to {SMOKE_OUT_DIR})"
        )
    finally:
        if not args.keep_tmp and SMOKE_OUT_DIR.exists():
            shutil.rmtree(SMOKE_OUT_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
