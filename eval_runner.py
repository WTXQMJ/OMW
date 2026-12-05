"""Unified policy evaluation runner locked to physical costs (alpha=0, hard mask)."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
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
    algo_name: Optional[str] = None,
    eval_mode: str = "deterministic",
    run_dir: str = "",
    results_dir: Optional[Path] = None,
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
    on_time_flags: List[float] = []
    valid_steps_list: List[int] = []
    wait_ratios: List[float] = []
    pa_wait_ratios: List[float] = []
    ta_hold_ratios: List[float] = []
    aa_idle_ratios: List[float] = []
    jit_hoist_ratios: List[float] = []
    mold_switch_counts: List[float] = []
    total_trips_list: List[float] = []
    inference_times: List[float] = []
    trunc_penalties: List[float] = []
    breakdowns: Dict[str, List[float]] = {k: [] for k in COST_KEYS}

    seed_list = list(seeds)
    for seed in seed_list:
        t_ep_start = time.perf_counter()
        policy.reset_episode()
        ag, obs, mask, info = env.reset(seed=int(seed), progress=1.0)
        ep_wait_count = 0
        ep_steps = 0
        ag_steps = {"PA": 0, "TA": 0, "AA": 0}
        ag_waits = {"PA": 0, "TA": 0, "AA": 0}

        while ag is not None:
            assert obs is not None and mask is not None
            act = policy.select_action(ag, obs, mask, deterministic=True)
            ep_steps += 1
            ag_steps[ag] += 1
            if act == 0:
                ep_wait_count += 1
                ag_waits[ag] += 1
            ag, transitions, info = env.step(ag, act)
            if ag is not None:
                obs = info["next_obs"]
                mask = info["next_mask"]

        inference_times.append(time.perf_counter() - t_ep_start)
        tpcs.append(float(info["total_cost"]))
        t_now = float(info["t_now"])
        makespans.append(t_now)
        is_completed = bool(info["terminated"]) and not bool(info["is_max_time_fail"])
        completed_flags.append(1.0 if is_completed else 0.0)
        on_time_flags.append(1.0 if (is_completed and t_now <= scenario.t_deadline) else 0.0)
        valid_steps_list.append(int(info["valid_steps"]))
        wait_ratios.append(ep_wait_count / max(1, ep_steps))
        pa_wait_ratios.append(ag_waits["PA"] / max(1, ag_steps["PA"]))
        ta_hold_ratios.append(ag_waits["TA"] / max(1, ag_steps["TA"]))
        aa_idle_ratios.append(ag_waits["AA"] / max(1, ag_steps["AA"]))
        total_hoists = env.engine.jit_hoist_count + env.engine.buf_hoist_count
        jit_hoist_ratios.append(env.engine.jit_hoist_count / max(1, total_hoists))
        mold_switch_counts.append(float(env.engine.mold_switch_count))
        total_trips_list.append(float(env.engine.total_trips))
        trunc_penalties.append(float(info["trunc_fail_penalty"]))

        bd = info["cost_breakdown"]
        for k in COST_KEYS:
            breakdowns[k].append(float(bd[k]))

    resolved_algo = algo_name or policy_name
    seed_label: Any = (
        int(seed_list[0])
        if len(seed_list) == 1
        else (f"{seed_list[0]}..{seed_list[-1]}" if seed_list else "")
    )

    summary: Dict[str, Any] = {
        "algo_name": resolved_algo,
        "policy_name": policy_name,
        "scenario_name": scenario_name,
        "episodes": len(seed_list),
        "mean_tpc": float(np.mean(tpcs)),
        "std_tpc": float(np.std(tpcs)),
        "completion_rate": float(np.mean(completed_flags)),
        "on_time_rate": float(np.mean(on_time_flags)),
        "mean_makespan_h": float(np.mean(makespans)),
        "wait_ratio": float(np.mean(wait_ratios)),
        "pa_wait_ratio": float(np.mean(pa_wait_ratios)),
        "ta_hold_ratio": float(np.mean(ta_hold_ratios)),
        "aa_idle_ratio": float(np.mean(aa_idle_ratios)),
        "inference_time_s": float(np.mean(inference_times)),
        "jit_hoist_ratio": float(np.mean(jit_hoist_ratios)),
        "mold_switch_count": float(np.mean(mold_switch_counts)),
        "total_trips": float(np.mean(total_trips_list)),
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
        raw_row: Dict[str, Any] = {
            "algo_name": resolved_algo,
            "cost_setup": summary["cost_setup"],
            "cost_trip": summary["cost_trip"],
            "cost_hold": summary["cost_hold"],
            "cost_site_occ": summary["cost_site_occ"],
            "cost_demurrage": summary["cost_demurrage"],
            "cost_crane_idle": summary["cost_crane_idle"],
            "cost_deadline": summary["cost_deadline"],
            "cost_fail_penalty": summary["mean_trunc_fail_penalty"],
            "tpc": summary["mean_tpc"],
            "makespan": summary["mean_makespan_h"],
            "completion_rate": summary["completion_rate"],
            "on_time_rate": summary["on_time_rate"],
            "inference_time_s": summary["inference_time_s"],
            "jit_hoist_ratio": summary["jit_hoist_ratio"],
            "mold_switch_count": summary["mold_switch_count"],
            "total_trips": summary["total_trips"],
            "pa_wait_ratio": summary["pa_wait_ratio"],
            "ta_hold_ratio": summary["ta_hold_ratio"],
            "aa_idle_ratio": summary["aa_idle_ratio"],
            "scenario_name": scenario_name,
            "seed": seed_label,
            "eval_mode": eval_mode,
            "run_dir": str(run_dir),
        }
        raw_path, summary_path = active_logger.log_benchmark_dual(
            raw_row, results_dir=results_dir
        )
        print(f"[Eval] Appended raw -> {raw_path} | Updated summary -> {summary_path}")

    return summary


def export_deterministic_trace(
    policy: BasePolicy,
    scenario: ScenarioConfig,
    env_cfg: EnvConfig,
    seed: int,
    out_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Run one deterministic episode with enable_trace=True and export trace JSON."""
    trace_cfg = replace(
        env_cfg,
        alpha_init=0.0,
        enable_mask_annealing=False,
        soft_mask_anneal_end=0.0,
        enable_trace=True,
    )
    env = OMWEnv(scenario, trace_cfg)
    policy.reset_episode()
    ag, obs, mask, info = env.reset(seed=int(seed), progress=1.0)
    while ag is not None:
        assert obs is not None and mask is not None
        act = policy.select_action(ag, obs, mask, deterministic=True)
        ag, _, info = env.step(ag, act)
        if ag is not None:
            obs = info["next_obs"]
            mask = info["next_mask"]

    payload: Dict[str, Any] = {
        "seed": int(seed),
        "tpc": float(info["total_cost"]),
        "makespan": float(info["t_now"]),
        "terminated": bool(info["terminated"]),
        "is_max_time_fail": bool(info["is_max_time_fail"]),
        "completion_rate": 1.0
        if (bool(info["terminated"]) and not bool(info["is_max_time_fail"]))
        else 0.0,
        "cost_breakdown": {k: float(v) for k, v in info["cost_breakdown"].items()},
        "trunc_fail_penalty": float(info["trunc_fail_penalty"]),
        "num_events": len(env.engine.trace_log),
        "events": env.engine.trace_log,
    }
    if metadata:
        payload["metadata"] = metadata

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return target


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
    parser.add_argument("--algo-name", type=str, default="", help="Algorithm name in benchmark CSV (defaults to --policy).")
    parser.add_argument("--eval-mode", type=str, default="deterministic", help="Evaluation mode label.")
    parser.add_argument("--run-dir", type=str, default="", help="Associated run directory path.")
    parser.add_argument("--no-csv", action="store_true", help="Skip appending to benchmark CSVs.")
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
        algo_name=args.algo_name or args.policy,
        eval_mode=args.eval_mode,
        run_dir=args.run_dir,
    )


if __name__ == "__main__":
    main()
