"""Unified policy evaluation runner locked to physical costs (alpha=0, hard mask)."""

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from agents.base_policy import BasePolicy, RandomMaskedPolicy
from agents.heuristic_agent import HeuristicAgent
from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig, build_default_26_item_scenario
from env.omw_env import OMWEnv
from utils.logger import BenchmarkLogger


COST_KEYS = (
    "setup",
    "trip",
    "hold",
    "demurrage",
    "site_occ",
    "crane_idle",
    "deadline",
)


def evaluate_policy(
    policy: BasePolicy,
    scenario: ScenarioConfig,
    env_cfg: EnvConfig,
    seeds: Iterable[int],
    policy_name: str,
    scenario_name: str = "26_item",
    checkpoint_path: str = "",
    logger: Optional[BenchmarkLogger] = None,
    write_csv: bool = True,
) -> Dict[str, Any]:
    """Evaluate a policy with alpha=0.0 and soft_mask=False over fixed seeds."""
    eval_cfg = replace(
        env_cfg,
        alpha_init=0.0,
        enable_mask_annealing=False,
        soft_mask_anneal_end=0.0,
    )
    env = OMWEnv(scenario, eval_cfg)

    tpcs: List[float] = []
    makespans: List[float] = []
    completed_flags: List[float] = []
    valid_steps_list: List[int] = []
    wait_ratios: List[float] = []
    trunc_penalties: List[float] = []
    breakdowns: Dict[str, List[float]] = {k: [] for k in COST_KEYS}

    seed_list = list(seeds)
    for seed in seed_list:
        policy.reset_episode()
        ag, obs, mask, info = env.reset(seed=int(seed), progress=1.0)
        ep_wait_count = 0
        ep_steps = 0

        while ag is not None:
            assert obs is not None and mask is not None
            act = policy.select_action(ag, obs, mask, deterministic=True)
            ep_steps += 1
            if act == 0:
                ep_wait_count += 1
            ag, transitions, info = env.step(ag, act)
            if ag is not None:
                obs = info["next_obs"]
                mask = info["next_mask"]

        tpcs.append(float(info["total_cost"]))
        makespans.append(float(info["t_now"]))
        is_completed = bool(info["terminated"]) and not bool(info["is_max_time_fail"])
        completed_flags.append(1.0 if is_completed else 0.0)
        valid_steps_list.append(int(info["valid_steps"]))
        wait_ratios.append(ep_wait_count / max(1, ep_steps))
        trunc_penalties.append(float(info["trunc_fail_penalty"]))

        bd = info["cost_breakdown"]
        for k in COST_KEYS:
            breakdowns[k].append(float(bd[k]))

    summary: Dict[str, Any] = {
        "policy_name": policy_name,
        "scenario_name": scenario_name,
        "episodes": len(seed_list),
        "mean_tpc": float(np.mean(tpcs)),
        "std_tpc": float(np.std(tpcs)),
        "completion_rate": float(np.mean(completed_flags)),
        "mean_makespan_h": float(np.mean(makespans)),
        "wait_ratio": float(np.mean(wait_ratios)),
        "mean_valid_steps": float(np.mean(valid_steps_list)),
        "cost_setup": float(np.mean(breakdowns["setup"])),
        "cost_trip": float(np.mean(breakdowns["trip"])),
        "cost_hold": float(np.mean(breakdowns["hold"])),
        "cost_demurrage": float(np.mean(breakdowns["demurrage"])),
        "cost_site_occ": float(np.mean(breakdowns["site_occ"])),
        "cost_crane_idle": float(np.mean(breakdowns["crane_idle"])),
        "cost_deadline": float(np.mean(breakdowns["deadline"])),
        "mean_trunc_fail_penalty": float(np.mean(trunc_penalties)),
        "checkpoint": str(checkpoint_path),
    }

    print(
        f"[Eval] {policy_name} ({scenario_name}, n={len(seed_list)}): "
        f"TPC={summary['mean_tpc']:.2f} +/- {summary['std_tpc']:.2f} | "
        f"Comp={summary['completion_rate'] * 100:.1f}% | "
        f"Makespan={summary['mean_makespan_h']:.2f}h | "
        f"WaitRatio={summary['wait_ratio'] * 100:.1f}%"
    )

    if write_csv:
        active_logger = logger if logger is not None else BenchmarkLogger(run_name="eval")
        csv_file = active_logger.log_benchmark(summary)
        print(f"[Eval] Appended benchmark row -> {csv_file}")

    return summary


def _build_policy_from_args(args: argparse.Namespace, env_cfg: EnvConfig) -> BasePolicy:
    if args.policy == "heuristic":
        return HeuristicAgent(k_window=env_cfg.k_window)
    if args.policy == "random":
        return RandomMaskedPolicy(seed=args.seed_start)
    if args.policy == "mappo":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required when --policy mappo")
        from algo.mappo_trainer import MAPPOPolicy
        from config.train_config import TrainConfig

        train_cfg = TrainConfig()
        policy = MAPPOPolicy.from_checkpoint(args.checkpoint, env_cfg=env_cfg, train_cfg=train_cfg)
        return policy
    raise ValueError(f"Unsupported policy: {args.policy}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OMW policies under physical TPC.")
    parser.add_argument(
        "--policy",
        type=str,
        required=True,
        choices=["heuristic", "random", "mappo"],
        help="Policy family to evaluate.",
    )
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation seeds.")
    parser.add_argument("--seed-start", type=int, default=10000, help="Starting evaluation seed.")
    parser.add_argument("--checkpoint", type=str, default="", help="Checkpoint path for RL policies.")
    parser.add_argument("--scenario-name", type=str, default="26_item", help="Scenario label in CSV.")
    parser.add_argument("--no-csv", action="store_true", help="Skip appending to benchmark_results.csv.")
    args = parser.parse_args()

    env_cfg = EnvConfig()
    scenario = build_default_26_item_scenario()
    policy = _build_policy_from_args(args, env_cfg)
    seeds = [args.seed_start + i for i in range(args.episodes)]

    evaluate_policy(
        policy=policy,
        scenario=scenario,
        env_cfg=env_cfg,
        seeds=seeds,
        policy_name=args.policy,
        scenario_name=args.scenario_name,
        checkpoint_path=args.checkpoint,
        write_csv=not args.no_csv,
    )


if __name__ == "__main__":
    main()
