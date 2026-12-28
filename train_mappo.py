"""[LEGACY_ENTRY] 历史单算法 MAPPO 基线入口（仅支持 legacy 模式）；正式训练请统一使用 train_marl.py。"""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List

import numpy as np
import torch

from algo.mappo_trainer import MAPPOPolicy, MAPPOTrainer
from config.env_config import (
    EnvConfig,
    PROJECT_ROOT,
    RESULTS_DIR,
    create_run_dir,
    save_config_snapshot,
)
from config.scenario_schema import apply_scenario_cost_rates, load_scenario_json
from config.train_config import TrainConfig
from env_wrappers.omw_aec_env import OMWAECEnv
from eval_runner import evaluate_policy, export_deterministic_trace
from utils.logger import BenchmarkLogger
from utils.runtime_guard import DegeneracyMonitor, RuntimeGuard


DEFAULT_SCENARIO_PATH: Path = PROJECT_ROOT / "configs" / "scenarios" / "base_26.json"


def parse_args() -> argparse.Namespace:
    """解析 MAPPO 训练命令行参数。"""
    parser = argparse.ArgumentParser(description="Train MAPPO on OMW supply chain.")
    parser.add_argument(
        "--scenario",
        type=str,
        default=str(DEFAULT_SCENARIO_PATH),
        help="外部算例 JSON 路径（默认 configs/scenarios/base_26.json）。",
    )
    parser.add_argument("--episodes", type=int, default=2000, help="总训练回合数。")
    parser.add_argument("--rollout-episodes", type=int, default=16, help="每次 PPO 更新采集的完整回合数。")
    parser.add_argument("--ppo-epochs", type=int, default=5, help="每次更新的 PPO epoch 数。")
    parser.add_argument("--target-kl", type=float, default=0.02, help="KL 早停阈值（<=0 关闭）。")
    parser.add_argument("--seed", type=int, default=0, help="单次运行随机种子。")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="多随机种子列表（如 --seeds 0 1 2；设置后覆盖 --seed）。",
    )
    parser.add_argument("--alpha-init", type=float, default=0.2, help="初始 PBRS 势能引导系数。")
    parser.add_argument(
        "--critic-mode",
        type=str,
        default="multi_head",
        choices=["multi_head", "shared_onehot"],
        help="集中式 Critic 架构。",
    )
    parser.add_argument(
        "--actor-arch",
        type=str,
        default="shared_scorer",
        choices=["shared_scorer", "mlp"],
        help="PA Actor 网络架构。",
    )
    parser.add_argument("--no-popart", action="store_true", help="关闭 Critic PopArt 归一化。")
    parser.add_argument("--lr-actor", type=float, default=3e-4, help="Actor 学习率。")
    parser.add_argument("--lr-critic", type=float, default=5e-4, help="Critic 学习率。")
    parser.add_argument("--eval-interval", type=int, default=32, help="定期评测间隔（回合数）。")
    parser.add_argument("--eval-episodes", type=int, default=5, help="每次评测的固定种子数。")
    parser.add_argument("--save-interval", type=int, default=64, help="latest.pt 保存间隔（回合数）。")
    parser.add_argument("--algo-name", type=str, default="mappo", help="归档算法名称。")
    parser.add_argument("--scenario-name", type=str, default="", help="覆写日志中的算例名称。")
    parser.add_argument("--run-name", type=str, default="", help="运行标识名。")
    parser.add_argument(
        "--results-dir",
        "--results_dir",
        dest="results_dir",
        type=str,
        default=str(RESULTS_DIR),
        help="结果输出根目录（测试请重定向至 results/_smoke_tmp）。",
    )
    parser.add_argument("--resume", type=str, default="", help="恢复训练的检查点路径。")
    parser.add_argument("--no-csv", action="store_true", help="终评跳过写入 benchmark CSV。")
    parser.add_argument("--auto-plot", action="store_true", help="单种子终评后自动调用 plotter 输出单跑诊断图。")
    parser.add_argument("--wandb", action="store_true", help="启用 Weights & Biases 记录。")
    return parser.parse_args()


def set_global_seeds(seed: int) -> None:
    """设置 Python、NumPy 与 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_single_seed(args: argparse.Namespace, seed: int) -> Dict[str, Any]:
    """执行单随机种子定型期 MAPPO 训练、三道护栏体检与终评唯一主表落盘。"""
    set_global_seeds(seed)

    scenario = load_scenario_json(args.scenario)
    resolved_scenario_name = args.scenario_name or scenario.name
    resolved_run_name = args.run_name or f"{args.algo_name}_{resolved_scenario_name}_s{seed}"
    results_dir = Path(args.results_dir)

    env_cfg = apply_scenario_cost_rates(
        EnvConfig(alpha_init=args.alpha_init), scenario
    )
    train_cfg = TrainConfig(
        actor_arch=args.actor_arch,
        critic_mode=args.critic_mode,
        use_popart=not args.no_popart,
        rollout_episodes=args.rollout_episodes,
        total_episodes=args.episodes,
        ppo_epochs=args.ppo_epochs,
        target_kl=args.target_kl,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        seed=seed,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        save_interval=args.save_interval,
        algo_name=args.algo_name,
        scenario_name=resolved_scenario_name,
        run_name=resolved_run_name,
        use_wandb=args.wandb,
    )

    run_paths = create_run_dir(algo_name=train_cfg.algo_name, results_dir=results_dir)
    start_time_iso = datetime.now().isoformat(timespec="seconds")

    save_config_snapshot(
        run_paths=run_paths,
        algo_name=train_cfg.algo_name,
        scenario_name=train_cfg.scenario_name,
        seed=train_cfg.seed,
        start_time=start_time_iso,
        train_cfg=train_cfg,
        env_cfg=env_cfg,
        scenario=scenario,
        extra={"resumed_from": args.resume} if args.resume else None,
    )

    env = OMWAECEnv(
        scenario=scenario, cfg=env_cfg, obs_mode="mode_b", sync_scenario_cfg=False
    )
    policy = MAPPOPolicy(env_cfg, train_cfg)
    trainer = MAPPOTrainer(policy, train_cfg, env_cfg)

    runtime_guard = RuntimeGuard(max_rollbacks=3, lr_decay=0.5)
    degeneracy_monitor = DegeneracyMonitor(
        progress_threshold=0.40, wait_ratio_threshold=0.85
    )

    logger = BenchmarkLogger(
        run_name=train_cfg.run_name,
        log_dir=run_paths.logs_dir,
        use_wandb=train_cfg.use_wandb,
        wandb_project=train_cfg.wandb_project,
        wandb_config={**asdict(train_cfg), "alpha_init": env_cfg.alpha_init},
    )

    start_episode = 0
    update_iter = 0
    best_eval_tpc = float("inf")
    if args.resume:
        meta = trainer.load_checkpoint(args.resume)
        start_episode = meta["episode"]
        update_iter = meta.get("update_iter", 0)
        best_eval_tpc = meta["best_eval_tpc"]
        print(
            f"[Train] Resumed from {args.resume} at episode={start_episode}, "
            f"update_iter={update_iter}, best_eval_tpc={best_eval_tpc:.2f}"
        )

    best_ckpt = run_paths.checkpoints_dir / "best_tpc.pt"
    latest_ckpt = run_paths.checkpoints_dir / "latest.pt"
    best_trace_path = run_paths.logs_dir / "best_trace.json"
    eval_seeds = [train_cfg.eval_seed_start + i for i in range(train_cfg.eval_episodes)]

    # 预先落盘初始健康 latest.pt，确保首次更新遇 NaN/Inf 亦有安全回滚点
    trainer.save_checkpoint(
        latest_ckpt,
        episode=start_episode,
        progress=min(1.0, float(start_episode) / float(max(1, train_cfg.total_episodes))),
        best_eval_tpc=best_eval_tpc,
        update_iter=update_iter,
        algo_name=train_cfg.algo_name,
        scenario_name=train_cfg.scenario_name,
        run_timestamp=run_paths.run_timestamp,
        seed=train_cfg.seed,
    )

    print(
        f"[Train] Starting MAPPO: scenario={resolved_scenario_name} (N={scenario.n_items}), "
        f"run_dir={run_paths.run_dir}, device={policy.device}, "
        f"episodes={start_episode}->{train_cfg.total_episodes}, "
        f"rollout_ep={train_cfg.rollout_episodes}, ppo_epochs={train_cfg.ppo_epochs}, "
        f"target_kl={train_cfg.target_kl}, popart={train_cfg.use_popart}"
    )

    t0 = time.perf_counter()
    ep = start_episode

    while ep < train_cfg.total_episodes:
        batch_eps = min(train_cfg.rollout_episodes, train_cfg.total_episodes - ep)
        rollout_stats = trainer.collect_rollout(
            env=env,
            num_episodes=batch_eps,
            start_episode=ep,
            total_episodes=train_cfg.total_episodes,
            base_seed=train_cfg.seed,
        )
        train_stats = trainer.update(runtime_guard=runtime_guard)
        if train_stats["health_ok"] < 0.5:
            runtime_guard.trigger_rollback(
                reason=trainer.last_health_error,
                latest_ckpt_path=latest_ckpt,
                reload_fn=lambda p: trainer.load_checkpoint(p, restore_rng=False),
                optimizers=trainer.get_optimizers(),
            )
            continue

        update_iter += 1
        ep += batch_eps
        progress = min(1.0, float(ep) / float(max(1, train_cfg.total_episodes)))

        elapsed = time.perf_counter() - t0
        metrics = {
            **rollout_stats,
            **train_stats,
            "progress": progress,
            "elapsed_s": elapsed,
        }
        logger.log_train(step=ep, metrics=metrics)

        print(
            f"[Ep {ep:4d}/{train_cfg.total_episodes}] "
            f"TPC={rollout_stats['rollout_mean_tpc']:.0f} | "
            f"Comp={rollout_stats['rollout_completion_rate'] * 100:.0f}% | "
            f"Makespan={rollout_stats['rollout_mean_makespan_h']:.1f}h | "
            f"PLoss={train_stats['policy_loss']:.4f} | "
            f"VLoss={train_stats['value_loss']:.4f} | "
            f"Ent={train_stats['entropy']:.3f} | "
            f"KL={train_stats['approx_kl']:.4f} | "
            f"alpha={rollout_stats['alpha']:.3f}"
        )

        should_eval = (ep % train_cfg.eval_interval == 0) or (ep >= train_cfg.total_episodes)
        eval_tpc_val: object = ""
        eval_makespan_val: object = ""
        eval_comp_val: object = ""
        if should_eval:
            # 训练期定期评测严禁写入正式 benchmark_raw.csv（write_csv=False），防污染主表
            eval_summary = evaluate_policy(
                policy=policy,
                scenario=scenario,
                env_cfg=env_cfg,
                seeds=eval_seeds,
                policy_name=f"mappo_ep{ep}",
                scenario_name=train_cfg.scenario_name,
                checkpoint_path=str(best_ckpt),
                logger=logger,
                write_csv=False,
                algo_name=train_cfg.algo_name,
                eval_mode="train_eval",
                run_dir=str(run_paths.run_dir),
                results_dir=results_dir,
            )
            degeneracy_monitor.inspect(
                progress=progress,
                episode=ep,
                eval_summary=eval_summary,
                entropy=float(train_stats["entropy"]),
            )
            eval_tpc_val = eval_summary["mean_tpc"]
            eval_makespan_val = eval_summary["mean_makespan_h"]
            eval_comp_val = eval_summary["completion_rate"]
            logger.log_train(
                step=ep,
                metrics={
                    "eval_mean_tpc": eval_summary["mean_tpc"],
                    "eval_completion_rate": eval_summary["completion_rate"],
                    "eval_makespan_h": eval_summary["mean_makespan_h"],
                },
            )
            is_better = (
                eval_summary["completion_rate"] >= 1.0
                and eval_summary["mean_tpc"] < best_eval_tpc
            )
            if is_better or (
                best_eval_tpc == float("inf") and eval_summary["completion_rate"] > 0.0
            ):
                best_eval_tpc = eval_summary["mean_tpc"]
                trainer.save_checkpoint(
                    best_ckpt,
                    episode=ep,
                    progress=progress,
                    best_eval_tpc=best_eval_tpc,
                    update_iter=update_iter,
                    algo_name=train_cfg.algo_name,
                    scenario_name=train_cfg.scenario_name,
                    run_timestamp=run_paths.run_timestamp,
                    seed=train_cfg.seed,
                )
                export_deterministic_trace(
                    policy=policy,
                    scenario=scenario,
                    env_cfg=env_cfg,
                    seed=eval_seeds[0],
                    out_path=best_trace_path,
                    metadata={
                        "algo_name": train_cfg.algo_name,
                        "scenario_name": train_cfg.scenario_name,
                        "update_iter": update_iter,
                        "episode": ep,
                        "eval_mean_tpc": best_eval_tpc,
                    },
                )
                print(
                    f"[Train] New best checkpoint saved -> {best_ckpt} "
                    f"(TPC={best_eval_tpc:.2f}), trace -> {best_trace_path}"
                )

        logger.log_train_metrics(
            {
                "update_iter": update_iter,
                "total_episodes": ep,
                "progress": progress,
                "alpha": rollout_stats["alpha"],
                "soft_mask_on": int(bool(rollout_stats["soft_mask_on"])),
                "mean_ep_return": rollout_stats["mean_ep_return"],
                "eval_tpc": eval_tpc_val,
                "eval_makespan": eval_makespan_val,
                "eval_completion_rate": eval_comp_val,
                "pa_actor_loss": train_stats["pa_actor_loss"],
                "ta_actor_loss": train_stats["ta_actor_loss"],
                "aa_actor_loss": train_stats["aa_actor_loss"],
                "critic_loss": train_stats["critic_loss"],
                "entropy": train_stats["entropy"],
                "approx_kl": train_stats["approx_kl"],
                "pa_wait_ratio": rollout_stats["pa_wait_ratio"],
                "ta_hold_ratio": rollout_stats["ta_hold_ratio"],
                "aa_idle_ratio": rollout_stats["aa_idle_ratio"],
            }
        )

        if (ep % train_cfg.save_interval == 0) or (ep >= train_cfg.total_episodes):
            trainer.save_checkpoint(
                latest_ckpt,
                episode=ep,
                progress=progress,
                best_eval_tpc=best_eval_tpc,
                update_iter=update_iter,
                algo_name=train_cfg.algo_name,
                scenario_name=train_cfg.scenario_name,
                run_timestamp=run_paths.run_timestamp,
                seed=train_cfg.seed,
            )

    # 训练结束仅对最优权重 best_tpc.pt（若不存在回退 latest.pt）执行 1 次正式终评落盘主表
    final_ckpt = best_ckpt if best_ckpt.exists() else latest_ckpt
    final_policy = MAPPOPolicy.from_checkpoint(
        final_ckpt, env_cfg=env_cfg, train_cfg=train_cfg, device=policy.device
    )
    final_summary = evaluate_policy(
        policy=final_policy,
        scenario=scenario,
        env_cfg=env_cfg,
        seeds=eval_seeds,
        policy_name=f"{train_cfg.algo_name}_best_s{train_cfg.seed}",
        scenario_name=train_cfg.scenario_name,
        checkpoint_path=str(final_ckpt),
        logger=logger,
        write_csv=not args.no_csv,
        algo_name=train_cfg.algo_name,
        eval_mode="final_best_eval",
        run_dir=str(run_paths.run_dir),
        results_dir=results_dir,
    )

    logger.close()

    if args.auto_plot:
        from utils.plotter import plot_run_figures

        plot_run_figures(run_paths.run_dir)
    print(
        f"[Train] Seed {seed} finished in {time.perf_counter() - t0:.1f}s. "
        f"Best eval TPC={final_summary['mean_tpc']:.2f} | "
        f"Comp={final_summary['completion_rate'] * 100:.1f}% | "
        f"Rollbacks={runtime_guard.rollback_count}"
    )
    return {
        "seed": seed,
        "run_dir": str(run_paths.run_dir),
        "tpc": float(final_summary["mean_tpc"]),
        "completion_rate": float(final_summary["completion_rate"]),
        "makespan": float(final_summary["mean_makespan_h"]),
        "pa_wait_ratio": float(final_summary["pa_wait_ratio"]),
        "ta_hold_ratio": float(final_summary["ta_hold_ratio"]),
        "aa_idle_ratio": float(final_summary["aa_idle_ratio"]),
        "rollbacks": int(runtime_guard.rollback_count),
    }


def main() -> None:
    """支持单种子或多种子顺序运行的定型期 MAPPO 训练与 Gate-M 体检汇总入口。"""
    args = parse_args()
    seed_list: List[int] = list(args.seeds) if args.seeds is not None else [int(args.seed)]
    seed_results: List[Dict[str, Any]] = []
    for s in seed_list:
        seed_results.append(_train_single_seed(args, int(s)))

    # 多种子实测完成后打印 Gate-M (M2/M3) 快速体检摘要
    tpcs = [r["tpc"] for r in seed_results]
    comps = [r["completion_rate"] for r in seed_results]
    max_wait = max(
        max(r["pa_wait_ratio"], r["ta_hold_ratio"], r["aa_idle_ratio"])
        for r in seed_results
    )
    best_rule_str = ""
    br_cfg = PROJECT_ROOT / "configs" / "best_rule_config.json"
    if br_cfg.exists():
        with br_cfg.open("r", encoding="utf-8") as f:
            br = json.load(f)
        br_tpc = float(br.get("tpc", float("nan")))
        if np.isfinite(br_tpc):
            best_rule_str = f" | Best-Rule TPC={br_tpc:.2f} (beats_best_rule={float(np.mean(tpcs)) < br_tpc})"

    print(
        f"[Gate-M Summary] seeds={seed_list} | rollout_ep={args.rollout_episodes} | "
        f"TPC={float(np.mean(tpcs)):.2f} +/- {float(np.std(tpcs)):.2f} | "
        f"min_Comp={min(comps) * 100:.1f}% | max_Wait/Hold/Idle={max_wait * 100:.1f}%{best_rule_str}"
    )


if __name__ == "__main__":
    main()
