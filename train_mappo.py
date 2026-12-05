"""Main training entry point for MAPPO on the 26-item OMW benchmark."""

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import random
import time

import numpy as np
import torch

from algo.mappo_trainer import MAPPOPolicy, MAPPOTrainer
from config.env_config import EnvConfig, create_run_dir, save_config_snapshot
from config.scenario_schema import build_default_26_item_scenario
from config.train_config import TrainConfig
from env.omw_env import OMWEnv
from eval_runner import evaluate_policy, export_deterministic_trace
from utils.logger import BenchmarkLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MAPPO on OMW supply chain.")
    parser.add_argument("--episodes", type=int, default=500, help="Total training episodes.")
    parser.add_argument("--rollout-episodes", type=int, default=16, help="Episodes per PPO update.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--alpha-init", type=float, default=0.2, help="Initial PBRS shaping weight.")
    parser.add_argument(
        "--critic-mode",
        type=str,
        default="multi_head",
        choices=["multi_head", "shared_onehot"],
        help="Centralized critic architecture.",
    )
    parser.add_argument(
        "--actor-arch",
        type=str,
        default="shared_scorer",
        choices=["shared_scorer", "mlp"],
        help="PA actor network architecture.",
    )
    parser.add_argument("--no-popart", action="store_true", help="Disable PopArt normalization.")
    parser.add_argument("--lr-actor", type=float, default=3e-4, help="Actor learning rate.")
    parser.add_argument("--lr-critic", type=float, default=5e-4, help="Critic learning rate.")
    parser.add_argument("--eval-interval", type=int, default=32, help="Eval frequency in episodes.")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Seeds per evaluation.")
    parser.add_argument("--save-interval", type=int, default=64, help="Checkpoint save frequency.")
    parser.add_argument("--algo-name", type=str, default="mappo", help="Algorithm name for run archiving.")
    parser.add_argument("--scenario-name", type=str, default="26_item", help="Scenario name for metadata.")
    parser.add_argument("--run-name", type=str, default="mappo_26item", help="Run identifier.")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint path to resume from.")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
    return parser.parse_args()


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_global_seeds(args.seed)

    env_cfg = EnvConfig(alpha_init=args.alpha_init)
    train_cfg = TrainConfig(
        actor_arch=args.actor_arch,
        critic_mode=args.critic_mode,
        use_popart=not args.no_popart,
        rollout_episodes=args.rollout_episodes,
        total_episodes=args.episodes,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        seed=args.seed,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        save_interval=args.save_interval,
        algo_name=args.algo_name,
        scenario_name=args.scenario_name,
        run_name=args.run_name,
        use_wandb=args.wandb,
    )

    run_paths = create_run_dir(algo_name=train_cfg.algo_name)
    start_time_iso = datetime.now().isoformat(timespec="seconds")

    scenario = build_default_26_item_scenario()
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

    env = OMWEnv(scenario, env_cfg)
    policy = MAPPOPolicy(env_cfg, train_cfg)
    trainer = MAPPOTrainer(policy, train_cfg, env_cfg)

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

    print(
        f"[Train] Starting MAPPO: run_dir={run_paths.run_dir}, device={policy.device}, "
        f"episodes={start_episode}->{train_cfg.total_episodes}, "
        f"rollout_ep={train_cfg.rollout_episodes}, critic={train_cfg.critic_mode}, "
        f"popart={train_cfg.use_popart}"
    )

    t0 = time.perf_counter()
    ep = start_episode
    last_eval_ep = -1

    while ep < train_cfg.total_episodes:
        batch_eps = min(train_cfg.rollout_episodes, train_cfg.total_episodes - ep)
        rollout_stats = trainer.collect_rollout(
            env=env,
            num_episodes=batch_eps,
            start_episode=ep,
            total_episodes=train_cfg.total_episodes,
            base_seed=train_cfg.seed,
        )
        train_stats = trainer.update()
        update_iter += 1
        ep += batch_eps
        progress = min(1.0, float(ep) / float(max(1, train_cfg.total_episodes)))

        elapsed = time.perf_counter() - t0
        metrics = {**rollout_stats, **train_stats, "progress": progress, "elapsed_s": elapsed}
        logger.log_train(step=ep, metrics=metrics)

        print(
            f"[Ep {ep:4d}/{train_cfg.total_episodes}] "
            f"TPC={rollout_stats['rollout_mean_tpc']:.0f} | "
            f"Comp={rollout_stats['rollout_completion_rate'] * 100:.0f}% | "
            f"Makespan={rollout_stats['rollout_mean_makespan_h']:.1f}h | "
            f"PLoss={train_stats['policy_loss']:.4f} | "
            f"VLoss={train_stats['value_loss']:.4f} | "
            f"Ent={train_stats['entropy']:.3f} | "
            f"alpha={rollout_stats['alpha']:.3f}"
        )

        should_eval = (ep % train_cfg.eval_interval == 0) or (ep >= train_cfg.total_episodes)
        eval_tpc_val: object = ""
        eval_makespan_val: object = ""
        eval_comp_val: object = ""
        if should_eval:
            last_eval_ep = ep
            eval_summary = evaluate_policy(
                policy=policy,
                scenario=scenario,
                env_cfg=env_cfg,
                seeds=eval_seeds,
                policy_name=f"mappo_ep{ep}",
                scenario_name=train_cfg.scenario_name,
                checkpoint_path=str(best_ckpt),
                logger=logger,
                write_csv=True,
                algo_name=train_cfg.algo_name,
                eval_mode="train_eval",
                run_dir=str(run_paths.run_dir),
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
            if is_better or (best_eval_tpc == float("inf") and eval_summary["completion_rate"] > 0.0):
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

    if last_eval_ep != ep:
        evaluate_policy(
            policy=policy,
            scenario=scenario,
            env_cfg=env_cfg,
            seeds=eval_seeds,
            policy_name=f"mappo_final_ep{ep}",
            scenario_name=train_cfg.scenario_name,
            checkpoint_path=str(latest_ckpt),
            logger=logger,
            write_csv=True,
            algo_name=train_cfg.algo_name,
            eval_mode="train_eval_final",
            run_dir=str(run_paths.run_dir),
        )

    logger.close()
    print(f"[Train] Finished in {time.perf_counter() - t0:.1f}s. Best eval TPC={best_eval_tpc:.2f}")


if __name__ == "__main__":
    main()
