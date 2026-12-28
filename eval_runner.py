"""统一策略评测入口：支持动态 JSON 算例、36 组规则预筛、双元启发式定标与 Post-Eval Gate 账本门禁。"""

import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from agents.alns_solver import ALNSSolver
from agents.base_metaheuristic import (
    load_genome,
    save_convergence_csv,
    save_genome,
)
from agents.base_policy import BasePolicy, RandomMaskedPolicy
from agents.heuristic_agent import HeuristicAgent
from agents.memetic_ga import MemeticGASolver
from agents.meta_decoder import MetaHeuristicPolicy
from agents.rule_baselines import (
    build_naive_fifo_policy,
    load_best_rule_policy,
    screen_rule_combinations,
)
from config.env_config import (
    EnvConfig,
    PROJECT_ROOT,
    RESULTS_DIR,
    create_run_dir,
    save_config_snapshot,
)
from config.perturbation_schema import PerturbationConfig, load_perturbation_json
from config.scenario_schema import (
    ScenarioConfig,
    apply_scenario_cost_rates,
    load_scenario_json,
)
from env_wrappers.omw_aec_env import OMWAECEnv
from env_wrappers.stochastic_engine import make_omw_env
from utils.logger import BenchmarkLogger


DEFAULT_SCENARIO_PATH: Path = PROJECT_ROOT / "configs" / "scenarios" / "base_26.json"
DEFAULT_BEST_RULE_CONFIG: Path = PROJECT_ROOT / "configs" / "best_rule_config.json"

COST_KEYS = (
    "setup",
    "trip",
    "hold",
    "demurrage",
    "site_occ",
    "crane_idle",
    "deadline",
)


def assert_post_eval_gate(env: OMWAECEnv, info: Dict[str, Any]) -> None:
    """Post-Eval Gate 账本公平门禁：阻断含引导/软掩码/负费/账本不守恒的脏数据落盘。"""
    assert abs(float(env.alpha)) < 1e-12, (
        f"[Post-Eval Gate] Eval 必须锁定 alpha == 0，实际 alpha={env.alpha}"
    )
    assert env.soft_mask_on is False, (
        f"[Post-Eval Gate] Eval 必须锁定 soft_mask_on == False，实际={env.soft_mask_on}"
    )

    bd = info["cost_breakdown"]
    total_cost = float(info["total_cost"])
    trunc_pen = float(info["trunc_fail_penalty"])
    assert np.isfinite(total_cost) and total_cost >= -1e-9, (
        f"[Post-Eval Gate] 非法 total_cost={total_cost}"
    )
    assert np.isfinite(trunc_pen) and trunc_pen >= -1e-9, (
        f"[Post-Eval Gate] 非法 trunc_fail_penalty={trunc_pen}"
    )

    item_sum = 0.0
    for k in COST_KEYS:
        val = float(bd[k])
        assert np.isfinite(val) and val >= -1e-9, (
            f"[Post-Eval Gate] 分项费用 cost_{k} 出现负值或 NaN/Inf: {val}"
        )
        item_sum += val

    ledger_err = abs((item_sum + trunc_pen) - total_cost)
    assert ledger_err < 1e-3, (
        f"[Post-Eval Gate] 7 项分项费用与总账不守恒: "
        f"sum(7项)+fail={item_sum + trunc_pen:.6f} vs TPC={total_cost:.6f} (err={ledger_err:.6f})"
    )


def _compute_cvar95(values: Sequence[float]) -> float:
    """计算最差 5% 上尾条件风险价值 CVaR95（空序列返回 0.0）。"""
    if not values:
        return 0.0
    arr = np.sort(np.asarray(values, dtype=np.float64))
    q95_idx = max(0, int(np.ceil(0.95 * len(arr))) - 1)
    return float(np.mean(arr[q95_idx:]))


def evaluate_policy(
    policy: BasePolicy,
    scenario: ScenarioConfig,
    env_cfg: EnvConfig,
    seeds: Iterable[int],
    policy_name: str,
    scenario_name: Optional[str] = None,
    checkpoint_path: str = "",
    logger: Optional[BenchmarkLogger] = None,
    write_csv: bool = True,
    algo_name: Optional[str] = None,
    eval_mode: str = "deterministic",
    run_dir: str = "",
    results_dir: Optional[Path] = None,
    obs_mode: str = "mode_b",
    perturbation: Optional[PerturbationConfig] = None,
    enable_transit_obs_ext: bool = False,
    model_seed: Any = "",
    write_mc_csv: bool = False,
) -> Dict[str, Any]:
    """在物理确定性或 CRN 随机扰动口径（alpha=0, soft_mask=False）下评测策略并执行双表分流与账本门禁。"""
    resolved_scenario_name = scenario_name or scenario.name
    pert_name = perturbation.name if perturbation is not None else "det"
    eval_cfg = apply_scenario_cost_rates(
        replace(
            env_cfg,
            alpha_init=0.0,
            enable_mask_annealing=False,
            soft_mask_anneal_end=0.0,
        ),
        scenario,
    )
    raw_env = make_omw_env(
        scenario=scenario,
        cfg=eval_cfg,
        perturbation=perturbation,
        enable_transit_obs_ext=bool(enable_transit_obs_ext),
    )
    env = OMWAECEnv(
        base_env=raw_env,
        obs_mode=obs_mode,
    )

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
    rework_counts: List[float] = []
    inference_times: List[float] = []
    trunc_penalties: List[float] = []
    breakdowns: Dict[str, List[float]] = {k: [] for k in COST_KEYS}
    mc_episode_rows: List[Dict[str, Any]] = []

    resolved_algo = algo_name or policy_name
    seed_list = list(seeds)
    for seed in seed_list:
        t_ep_start = time.perf_counter()
        policy.bind_env(env)
        policy.reset_episode()
        ag, obs, mask, info = env.reset_async(seed=int(seed), progress=1.0)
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
            ag, _, info = env.step_async(ag, act)
            if ag is not None:
                obs = info["next_obs"]
                mask = info["next_mask"]

        assert_post_eval_gate(env, info)
        inference_times.append(time.perf_counter() - t_ep_start)
        ep_tpc = float(info["total_cost"])
        tpcs.append(ep_tpc)
        t_now = float(info["t_now"])
        makespans.append(t_now)
        is_completed = bool(info["terminated"]) and not bool(info["is_max_time_fail"])
        comp_f = 1.0 if is_completed else 0.0
        on_time_f = 1.0 if (is_completed and t_now <= scenario.t_deadline) else 0.0
        completed_flags.append(comp_f)
        on_time_flags.append(on_time_f)
        valid_steps_list.append(int(info["valid_steps"]))
        wait_ratios.append(ep_wait_count / max(1, ep_steps))
        pa_wait_ratios.append(ag_waits["PA"] / max(1, ag_steps["PA"]))
        ta_hold_ratios.append(ag_waits["TA"] / max(1, ag_steps["TA"]))
        aa_idle_ratios.append(ag_waits["AA"] / max(1, ag_steps["AA"]))
        total_hoists = env.engine.jit_hoist_count + env.engine.buf_hoist_count
        jit_hoist_ratios.append(env.engine.jit_hoist_count / max(1, total_hoists))
        mold_switch_counts.append(float(env.engine.mold_switch_count))
        total_trips_list.append(float(env.engine.total_trips))
        ep_rework = int(info.get("rework_count", 0))
        rework_counts.append(float(ep_rework))
        ep_fail_pen = float(info["trunc_fail_penalty"])
        trunc_penalties.append(ep_fail_pen)

        bd = info["cost_breakdown"]
        for k in COST_KEYS:
            breakdowns[k].append(float(bd[k]))

        if write_mc_csv:
            mc_episode_rows.append(
                {
                    "algo_name": resolved_algo,
                    "scenario_name": resolved_scenario_name,
                    "perturbation_name": pert_name,
                    "model_seed": model_seed,
                    "mc_seed": int(seed),
                    "tpc": ep_tpc,
                    "makespan": t_now,
                    "completion_rate": comp_f,
                    "on_time_rate": on_time_f,
                    "rework_count": ep_rework,
                    "cost_setup": float(bd["setup"]),
                    "cost_trip": float(bd["trip"]),
                    "cost_hold": float(bd["hold"]),
                    "cost_site_occ": float(bd["site_occ"]),
                    "cost_demurrage": float(bd["demurrage"]),
                    "cost_crane_idle": float(bd["crane_idle"]),
                    "cost_deadline": float(bd["deadline"]),
                    "cost_fail_penalty": ep_fail_pen,
                    "eval_mode": eval_mode,
                    "run_dir": str(run_dir),
                }
            )

    seed_label: Any = (
        model_seed
        if model_seed != ""
        else (
            int(seed_list[0])
            if len(seed_list) == 1
            else (f"{seed_list[0]}..{seed_list[-1]}" if seed_list else "")
        )
    )
    tpc_cvar95 = _compute_cvar95(tpcs)
    makespan_cvar95 = _compute_cvar95(makespans)
    rework_mean = float(np.mean(rework_counts)) if rework_counts else 0.0

    summary: Dict[str, Any] = {
        "algo_name": resolved_algo,
        "policy_name": policy_name,
        "scenario_name": resolved_scenario_name,
        "perturbation_name": pert_name,
        "episodes": len(seed_list),
        "mean_tpc": float(np.mean(tpcs)),
        "std_tpc": float(np.std(tpcs)),
        "tpc_cvar95": tpc_cvar95,
        "completion_rate": float(np.mean(completed_flags)),
        "on_time_rate": float(np.mean(on_time_flags)),
        "mean_makespan_h": float(np.mean(makespans)),
        "makespan_cvar95": makespan_cvar95,
        "rework_count_mean": rework_mean,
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
        f"[Eval] {policy_name} ({resolved_scenario_name}/{pert_name}, n={len(seed_list)}): "
        f"TPC={summary['mean_tpc']:.2f} +/- {summary['std_tpc']:.2f} | "
        f"CVaR95={tpc_cvar95:.2f} | Comp={summary['completion_rate'] * 100:.1f}% | "
        f"Makespan={summary['mean_makespan_h']:.2f}h | Rework={rework_mean:.2f}",
        flush=True,
    )

    if write_csv:
        target_res_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
        active_logger = (
            logger
            if logger is not None
            else BenchmarkLogger(run_name="eval", log_dir=target_res_dir / "logs")
        )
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
            "tpc_cvar95": tpc_cvar95,
            "makespan": summary["mean_makespan_h"],
            "makespan_cvar95": makespan_cvar95,
            "completion_rate": summary["completion_rate"],
            "on_time_rate": summary["on_time_rate"],
            "rework_count_mean": rework_mean,
            "inference_time_s": summary["inference_time_s"],
            "jit_hoist_ratio": summary["jit_hoist_ratio"],
            "mold_switch_count": summary["mold_switch_count"],
            "total_trips": summary["total_trips"],
            "pa_wait_ratio": summary["pa_wait_ratio"],
            "ta_hold_ratio": summary["ta_hold_ratio"],
            "aa_idle_ratio": summary["aa_idle_ratio"],
            "scenario_name": resolved_scenario_name,
            "perturbation_name": pert_name,
            "seed": seed_label,
            "eval_mode": eval_mode,
            "run_dir": str(run_dir),
        }
        raw_path, summary_path = active_logger.log_benchmark_dual(
            raw_row, results_dir=target_res_dir
        )
        print(f"[Eval] Appended raw -> {raw_path} | Updated summary -> {summary_path}")

        if write_mc_csv and mc_episode_rows:
            run_mc_path = (Path(run_dir) / "logs" / "mc_episodes_raw.csv") if run_dir else None
            mc_path = active_logger.log_mc_episodes(
                mc_episode_rows, results_dir=target_res_dir, run_mc_csv=run_mc_path
            )
            print(f"[Eval] Appended {len(mc_episode_rows)} MC episodes -> {mc_path}")

    return summary


def export_deterministic_trace(
    policy: BasePolicy,
    scenario: ScenarioConfig,
    env_cfg: EnvConfig,
    seed: int,
    out_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
    obs_mode: str = "mode_b",
    perturbation: Optional[PerturbationConfig] = None,
    enable_transit_obs_ext: bool = False,
) -> Path:
    """在 enable_trace=True 下执行 1 局确定性/指定扰动推理并导出标准 best_trace.json。"""
    trace_cfg = apply_scenario_cost_rates(
        replace(
            env_cfg,
            alpha_init=0.0,
            enable_mask_annealing=False,
            soft_mask_anneal_end=0.0,
            enable_trace=True,
        ),
        scenario,
    )
    raw_env = make_omw_env(
        scenario=scenario,
        cfg=trace_cfg,
        perturbation=perturbation,
        enable_transit_obs_ext=bool(enable_transit_obs_ext),
    )
    env = OMWAECEnv(
        base_env=raw_env,
        obs_mode=obs_mode,
    )
    policy.bind_env(env)
    policy.reset_episode()
    ag, obs, mask, info = env.reset_async(seed=int(seed), progress=1.0)
    while ag is not None:
        assert obs is not None and mask is not None
        act = policy.select_action(ag, obs, mask, deterministic=True)
        ag, _, info = env.step_async(ag, act)
        if ag is not None:
            obs = info["next_obs"]
            mask = info["next_mask"]

    assert_post_eval_gate(env, info)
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


def _run_metaheuristic_multi_seed(
    algo: str,
    scenario: ScenarioConfig,
    env_cfg: EnvConfig,
    seeds: Sequence[int],
    results_dir: Path,
    max_iters: int,
    time_limit_s: float,
    n_workers: int,
    pop_size: int,
    write_csv: bool,
) -> Dict[str, Any]:
    """按多种子运行 Memetic GA 或 ALNS，归档最优解向量/收敛曲线/Trace 并逐种子写入主表。"""
    run_paths = create_run_dir(algo_name=algo, results_dir=results_dir)
    save_config_snapshot(
        run_paths=run_paths,
        algo_name=algo,
        scenario_name=scenario.name,
        seed=int(seeds[0]) if seeds else 0,
        start_time=datetime.now().isoformat(timespec="seconds"),
        train_cfg={
            "max_iters": max_iters,
            "time_limit_s": time_limit_s,
            "n_workers": n_workers,
            "pop_size": pop_size,
            "seeds": list(seeds),
        },
        env_cfg=env_cfg,
        scenario=scenario,
    )

    best_overall = None
    best_seed = int(seeds[0]) if seeds else 0
    tpcs: List[float] = []
    comps: List[float] = []
    search_times: List[float] = []

    for s in seeds:
        if algo == "memetic_ga":
            solver = MemeticGASolver(
                pop_size=pop_size,
                max_iters=max_iters,
                time_limit_s=time_limit_s,
                n_workers=n_workers,
                eval_seed=int(s),
            )
        elif algo == "alns":
            solver = ALNSSolver(
                max_iters=max_iters,
                time_limit_s=time_limit_s,
                n_workers=n_workers,
                eval_seed=int(s),
            )
        else:
            raise ValueError(f"Unsupported metaheuristic: {algo}")

        res = solver.solve(scenario=scenario, env_cfg=env_cfg, seed=int(s))
        tpcs.append(res.best_tpc)
        comps.append(res.completion_rate)
        search_times.append(res.search_time_s)
        print(
            f"[MetaEval] {algo} seed={s} ({scenario.name}): "
            f"TPC={res.best_tpc:.2f} | Comp={res.completion_rate*100:.1f}% | "
            f"Makespan={res.makespan_h:.2f}h | Search={res.search_time_s:.2f}s"
        )

        # 通过统一 evaluate_policy 执行 Post-Eval Gate 并将该种子 1 行写入 benchmark_raw.csv
        evaluate_policy(
            policy=res.best_policy,
            scenario=scenario,
            env_cfg=env_cfg,
            seeds=[int(s)],
            policy_name=f"{algo}_s{s}",
            scenario_name=scenario.name,
            write_csv=write_csv,
            algo_name=algo,
            eval_mode="deterministic",
            run_dir=str(run_paths.run_dir),
            results_dir=results_dir,
        )

        if best_overall is None or (
            res.completion_rate > best_overall.completion_rate
            or (
                res.completion_rate == best_overall.completion_rate
                and res.best_tpc < best_overall.best_tpc
            )
        ):
            best_overall = res
            best_seed = int(s)

    assert best_overall is not None
    genome_path = save_genome(
        best_overall.best_genome, run_paths.checkpoints_dir / "best_genome.npy"
    )
    curve_path = save_convergence_csv(
        best_overall.convergence_history, run_paths.logs_dir / "convergence_curve.csv"
    )
    trace_path = export_deterministic_trace(
        policy=best_overall.best_policy,
        scenario=scenario,
        env_cfg=env_cfg,
        seed=best_seed,
        out_path=run_paths.logs_dir / "best_trace.json",
        metadata={
            "algo_name": algo,
            "scenario_name": scenario.name,
            "best_seed": best_seed,
            "best_tpc": best_overall.best_tpc,
            "search_time_s": best_overall.search_time_s,
            "genome_path": str(genome_path),
        },
    )
    print(
        f"[MetaEval] {algo} 最优产物已归档 -> genome={genome_path} | "
        f"curve={curve_path} | trace={trace_path}"
    )

    return {
        "algo": algo,
        "run_dir": run_paths.run_dir,
        "tpc_mean": float(np.mean(tpcs)),
        "tpc_std": float(np.std(tpcs)),
        "completion_rate": float(np.mean(comps)),
        "mean_search_time_s": float(np.mean(search_times)),
        "best_tpc": float(best_overall.best_tpc),
    }


def _run_phase1a_suite(
    scenario: ScenarioConfig,
    env_cfg: EnvConfig,
    seeds: Sequence[int],
    results_dir: Path,
    best_rule_config: Path,
    max_iters_ga: int,
    max_iters_alns: int,
    time_limit_s: float,
    n_workers: int,
    pop_size: int,
    write_csv: bool,
    auto_plot: bool,
) -> None:
    """执行 Phase 1A 四级标尺定标：Random+Mask / 36组规则预筛(Best-Rule+Naive-FIFO) / Memetic GA / ALNS。"""
    # 1. Random+Mask (多种子)
    rand_tpcs: List[float] = []
    for s in seeds:
        r_sum = evaluate_policy(
            policy=RandomMaskedPolicy(seed=int(s)),
            scenario=scenario,
            env_cfg=env_cfg,
            seeds=[int(s)],
            policy_name=f"random_s{s}",
            scenario_name=scenario.name,
            write_csv=write_csv,
            algo_name="random_mask",
            eval_mode="deterministic",
            results_dir=results_dir,
        )
        rand_tpcs.append(r_sum["mean_tpc"])
    rand_tpc_mean = float(np.mean(rand_tpcs))

    # 2. 36 组规则网格预筛 -> 锁定 Best-Rule（同时评测 Naive-FIFO 对照）
    grid_csv = results_dir / "rule_grid_screening.csv"
    best_rule_pol, grid_records = screen_rule_combinations(
        scenario=scenario,
        env_cfg=env_cfg,
        eval_seed=int(seeds[0]),
        out_csv=grid_csv,
        best_config_path=best_rule_config,
    )
    print(
        f"[RuleGrid] 36 组规则预筛完成 -> {grid_csv} | "
        f"Top-1 Best-Rule: {best_rule_pol.rule_name} (TPC={grid_records[0]['tpc']:.2f})"
    )

    best_rule_paths = create_run_dir(algo_name="best_rule", results_dir=results_dir)
    best_rule_sum = evaluate_policy(
        policy=best_rule_pol,
        scenario=scenario,
        env_cfg=env_cfg,
        seeds=[int(seeds[0])],
        policy_name=best_rule_pol.rule_name,
        scenario_name=scenario.name,
        write_csv=write_csv,
        algo_name="best_rule",
        eval_mode="deterministic",
        run_dir=str(best_rule_paths.run_dir),
        results_dir=results_dir,
    )
    export_deterministic_trace(
        policy=best_rule_pol,
        scenario=scenario,
        env_cfg=env_cfg,
        seed=int(seeds[0]),
        out_path=best_rule_paths.logs_dir / "best_trace.json",
        metadata={"algo_name": "best_rule", "rule_name": best_rule_pol.rule_name},
    )

    evaluate_policy(
        policy=build_naive_fifo_policy(k_window=env_cfg.k_window),
        scenario=scenario,
        env_cfg=env_cfg,
        seeds=[int(seeds[0])],
        policy_name="naive_fifo",
        scenario_name=scenario.name,
        write_csv=write_csv,
        algo_name="naive_fifo",
        eval_mode="deterministic",
        results_dir=results_dir,
    )

    # 3. Memetic GA & ALNS (多种子)
    ga_info = _run_metaheuristic_multi_seed(
        algo="memetic_ga",
        scenario=scenario,
        env_cfg=env_cfg,
        seeds=seeds,
        results_dir=results_dir,
        max_iters=max_iters_ga,
        time_limit_s=time_limit_s,
        n_workers=n_workers,
        pop_size=pop_size,
        write_csv=write_csv,
    )
    alns_info = _run_metaheuristic_multi_seed(
        algo="alns",
        scenario=scenario,
        env_cfg=env_cfg,
        seeds=seeds,
        results_dir=results_dir,
        max_iters=max_iters_alns,
        time_limit_s=time_limit_s,
        n_workers=n_workers,
        pop_size=pop_size,
        write_csv=write_csv,
    )

    # 4. Checkpoint 03 四级标尺硬门禁断言
    br_tpc = best_rule_sum["mean_tpc"]
    assert best_rule_sum["completion_rate"] == 1.0, "Best-Rule 未 100% 完工"
    assert ga_info["completion_rate"] == 1.0, "Memetic GA 未 100% 完工"
    assert alns_info["completion_rate"] == 1.0, "ALNS 未 100% 完工"
    assert br_tpc < rand_tpc_mean, (
        f"Best-Rule ({br_tpc:.2f}) 必须严格优于 Random+Mask ({rand_tpc_mean:.2f})"
    )
    assert min(ga_info["tpc_mean"], alns_info["tpc_mean"]) <= br_tpc + 1e-6, (
        f"元启发式均值未达到不劣于 Best-Rule 门禁: "
        f"GA={ga_info['tpc_mean']:.2f}, ALNS={alns_info['tpc_mean']:.2f}, Best-Rule={br_tpc:.2f}"
    )

    print(
        f"[Phase1A Gate PASSED] ({scenario.name})\n"
        f"  Random+Mask : {rand_tpc_mean:.2f}\n"
        f"  Best-Rule   : {br_tpc:.2f} ({best_rule_pol.rule_name})\n"
        f"  Memetic GA  : {ga_info['tpc_mean']:.2f} +/- {ga_info['tpc_std']:.2f} "
        f"(best={ga_info['best_tpc']:.2f}, avg_search={ga_info['mean_search_time_s']:.1f}s)\n"
        f"  ALNS        : {alns_info['tpc_mean']:.2f} +/- {alns_info['tpc_std']:.2f} "
        f"(best={alns_info['best_tpc']:.2f}, avg_search={alns_info['mean_search_time_s']:.1f}s)"
    )

    # 5. 自动触发出版级绘图并校验 4 张核心图非空落盘（强制无头 Agg 后端防远端 GUI 阻塞）
    if auto_plot and write_csv:
        import matplotlib

        matplotlib.use("Agg", force=True)
        from utils.plotter import plot_benchmark_comparison, plot_run_figures

        print(f"[Phase1A Plot] 开始生成单跑与横向对比图表 -> {results_dir}", flush=True)

        for r_dir in (best_rule_paths.run_dir, ga_info["run_dir"], alns_info["run_dir"]):
            plot_run_figures(r_dir)
        comp_out = results_dir / "comparison_figures"
        plot_benchmark_comparison(
            results_dir=results_dir,
            out_dir=comp_out,
            t_deadline=scenario.t_deadline,
        )
        for req_png in ("cost_breakdown_stacked.png", "multi_seed_boxplot.png"):
            p = comp_out / req_png
            assert p.exists() and p.stat().st_size > 0, f"缺少对比图: {p}"
        for req_trace_png in ("pta_synchronized_gantt.png", "physical_state_trajectory.png"):
            p = ga_info["run_dir"] / "figures" / req_trace_png
            assert p.exists() and p.stat().st_size > 0, f"缺少机理图: {p}"
        print(f"[Phase1A Plot PASSED] 全部核心出版级图表已非空生成 -> {comp_out}")


def _build_policy_from_args(
    args: argparse.Namespace,
    scenario: ScenarioConfig,
    env_cfg: EnvConfig,
    best_rule_cfg_path: Path,
) -> BasePolicy:
    """根据 CLI 参数构造单个待评测 BasePolicy 实例。"""
    if args.policy == "heuristic":
        return HeuristicAgent(k_window=env_cfg.k_window)
    if args.policy == "naive_fifo":
        return build_naive_fifo_policy(k_window=env_cfg.k_window)
    if args.policy == "best_rule":
        if best_rule_cfg_path.exists():
            return load_best_rule_policy(best_rule_cfg_path, k_window=env_cfg.k_window)
        pol, _ = screen_rule_combinations(scenario=scenario, env_cfg=env_cfg)
        return pol
    if args.policy == "random":
        return RandomMaskedPolicy(seed=args.seed_start)
    if args.policy == "genome":
        if not args.genome:
            raise ValueError("--genome <path.npy> is required when --policy genome")
        g = load_genome(args.genome)
        return MetaHeuristicPolicy(
            genome=g, n_items=scenario.n_items, k_window=env_cfg.k_window
        )
    if args.policy == "mappo":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required when --policy mappo")
        from algo.registry import load_policy

        return load_policy("mappo", args.checkpoint, env_cfg=env_cfg)

    # 支持通过注册中心加载任意 Phase 2/3 MARL 算法检查点
    from algo.registry import list_algos, load_policy

    if args.policy in set(list_algos()):
        if not args.checkpoint:
            raise ValueError(f"--checkpoint is required when --policy {args.policy}")
        return load_policy(args.policy, args.checkpoint, env_cfg=env_cfg)

    raise ValueError(f"Unsupported policy: {args.policy}")


def main() -> None:
    """统一命令行评测入口（支持确定性、CRN 50 局蒙特卡洛与全算法注册中心加载）。"""
    from algo.registry import list_algos

    policy_choices = sorted(
        set(
            [
                "",
                "heuristic",
                "best_rule",
                "naive_fifo",
                "random",
                "memetic_ga",
                "alns",
                "genome",
                "mappo",
            ]
            + list_algos()
        )
    )
    parser = argparse.ArgumentParser(
        description="OMW 统一物理账本评测、36 组规则预筛、Phase 1A 定标与 Phase 3 CRN 蒙特卡洛入口"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=str(DEFAULT_SCENARIO_PATH),
        help="外部算例 JSON 文件路径（默认 configs/scenarios/base_26.json）。",
    )
    parser.add_argument(
        "--perturbation",
        type=str,
        default="",
        help="正交随机扰动 JSON 路径（留空或 det.json 为全确定性基线）。",
    )
    parser.add_argument(
        "--mc-episodes",
        "--mc_episodes",
        dest="mc_episodes",
        type=int,
        default=0,
        help="CRN 蒙特卡洛评测局数（>0 时使用固定共享种子池 1000..1000+N-1 并双表分流落盘）。",
    )
    parser.add_argument(
        "--mc-seed-start",
        type=int,
        default=1000,
        help="CRN 共享扰动起始种子（默认 1000）。",
    )
    parser.add_argument(
        "--enable-transit-obs-ext",
        action="store_true",
        help="开启在途交通扩展观测（TA 11 维, AA 9 维, Critic 29/32 维）。",
    )
    parser.add_argument(
        "--obs-mode",
        type=str,
        default="mode_b",
        choices=["mode_b", "mode_a"],
        help="评测观测模式（mode_b | mode_a）。",
    )
    parser.add_argument(
        "--model-seed",
        type=str,
        default="",
        help="待评模型的训练随机种子标识（写入 benchmark_mc_raw.csv）。",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="",
        choices=policy_choices,
        help="单策略评测类型（支持规则、静态基因与所有已注册 MARL 算法）。",
    )
    parser.add_argument(
        "--screen-rules",
        "--screen_rules",
        dest="screen_rules",
        action="store_true",
        help="执行 PA(4)×TA(3)×AA(3)=36 组固定规则网格预筛并锁定 Best-Rule。",
    )
    parser.add_argument(
        "--benchmark-suite",
        "--benchmark_suite",
        dest="benchmark_suite",
        type=str,
        default="",
        choices=["", "phase1a"],
        help="一键运行指定阶段的完整基准套件（如 phase1a 四级标尺）。",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="显式指定多种子列表（如 --seeds 0 1 2 3 4）。",
    )
    parser.add_argument("--episodes", type=int, default=5, help="未传 --seeds 时的评测局数。")
    parser.add_argument("--seed-start", type=int, default=10000, help="起始评测种子。")
    parser.add_argument("--checkpoint", type=str, default="", help="RL 模型权重路径。")
    parser.add_argument("--genome", type=str, default="", help="静态解向量 best_genome.npy 路径。")
    parser.add_argument(
        "--best-rule-config",
        type=str,
        default="",
        help="Best-Rule 配置文件路径（默认正式运行写 configs/best_rule_config.json）。",
    )
    parser.add_argument("--scenario-name", type=str, default="", help="覆写 CSV 中的算例名。")
    parser.add_argument("--algo-name", type=str, default="", help="覆写 CSV 中的算法名。")
    parser.add_argument("--eval-mode", type=str, default="deterministic", help="评测模式标签。")
    parser.add_argument("--run-dir", type=str, default="", help="关联批次目录路径。")
    parser.add_argument(
        "--results-dir",
        "--results_dir",
        dest="results_dir",
        type=str,
        default=str(RESULTS_DIR),
        help="结果输出根目录（测试请重定向至 results/_smoke_tmp）。",
    )
    parser.add_argument("--max-iters", type=int, default=80, help="Memetic GA 最大代数。")
    parser.add_argument("--alns-iters", type=int, default=200, help="ALNS 最大迭代轮数。")
    parser.add_argument("--time-limit-s", type=float, default=180.0, help="单种子搜索时间上限（秒）。")
    parser.add_argument("--pop-size", type=int, default=36, help="Memetic GA 种群规模。")
    parser.add_argument("--n-workers", type=int, default=1, help="元启发式并行评估进程数。")
    parser.add_argument(
        "--crane-billing-mode",
        type=str,
        choices=["legacy", "s_curve"],
        default="s_curve",
        help="塔吊计费模式：s_curve（主线默认）或 legacy（回归兼容）。",
    )
    parser.add_argument("--c-starve", type=float, default=350.0, help="s_curve 窝工费率（元/h）。")
    parser.add_argument("--starve-buf-h", type=float, default=4.0, help="s_curve 缓冲时长（h）。")
    parser.add_argument(
        "--scale-ref-cost",
        action="store_true",
        default=True,
        help="开启多规模尺度无关归一化与 c_ref(N)=10000*N/26 动态定标（默认开启）。",
    )
    parser.add_argument(
        "--no-scale-ref-cost",
        action="store_false",
        dest="scale_ref_cost",
        help="关闭多规模 c_ref(N) 动态定标。",
    )
    parser.add_argument("--no-csv", action="store_true", help="跳过写入 benchmark CSV。")
    parser.add_argument("--no-plot", action="store_true", help="Phase 1A 套件完成后跳过自动出图。")
    args = parser.parse_args()

    scenario = load_scenario_json(args.scenario)
    perturbation: Optional[PerturbationConfig] = (
        load_perturbation_json(args.perturbation) if args.perturbation else None
    )
    env_cfg = apply_scenario_cost_rates(
        EnvConfig(
            crane_billing_mode=args.crane_billing_mode,
            c_starve=float(args.c_starve),
            starve_buf_h=float(args.starve_buf_h),
            scale_ref_cost=bool(args.scale_ref_cost),
        ),
        scenario,
    )
    results_dir = Path(args.results_dir)
    is_smoke_dir = "_smoke_tmp" in str(results_dir).replace("\\", "/")
    best_rule_cfg_path = (
        Path(args.best_rule_config)
        if args.best_rule_config
        else (
            results_dir / "best_rule_config.json"
            if is_smoke_dir
            else DEFAULT_BEST_RULE_CONFIG
        )
    )
    use_mc = int(args.mc_episodes) > 0
    if use_mc:
        seeds = [int(args.mc_seed_start) + i for i in range(int(args.mc_episodes))]
    elif args.seeds is not None:
        seeds = list(args.seeds)
    else:
        seeds = [args.seed_start + i for i in range(args.episodes)]

    if args.screen_rules:
        grid_csv = results_dir / "rule_grid_screening.csv"
        best_pol, recs = screen_rule_combinations(
            scenario=scenario,
            env_cfg=env_cfg,
            eval_seed=int(seeds[0]),
            out_csv=grid_csv,
            best_config_path=best_rule_cfg_path,
        )
        print(
            f"[RuleGrid] 36 组规则预筛完成 ({scenario.name}) -> {grid_csv}\n"
            f"  Best-Rule Config -> {best_rule_cfg_path}\n"
            f"  Top-3:"
        )
        for rec in recs[:3]:
            print(
                f"    #{rec['rank']} {rec['rule_name']} | TPC={rec['tpc']:.2f} | "
                f"Makespan={rec['makespan']:.2f}h | Comp={rec['completion_rate']*100:.0f}%"
            )
        if not args.policy and not args.benchmark_suite:
            return

    if args.benchmark_suite == "phase1a":
        _run_phase1a_suite(
            scenario=scenario,
            env_cfg=env_cfg,
            seeds=seeds,
            results_dir=results_dir,
            best_rule_config=best_rule_cfg_path,
            max_iters_ga=args.max_iters,
            max_iters_alns=args.alns_iters,
            time_limit_s=args.time_limit_s,
            n_workers=args.n_workers,
            pop_size=args.pop_size,
            write_csv=not args.no_csv,
            auto_plot=not args.no_plot,
        )
        return

    if not args.policy:
        parser.error("请指定 --policy、--screen-rules 或 --benchmark-suite")

    if args.policy in ("memetic_ga", "alns"):
        iters = args.max_iters if args.policy == "memetic_ga" else args.alns_iters
        _run_metaheuristic_multi_seed(
            algo=args.policy,
            scenario=scenario,
            env_cfg=env_cfg,
            seeds=seeds,
            results_dir=results_dir,
            max_iters=iters,
            time_limit_s=args.time_limit_s,
            n_workers=args.n_workers,
            pop_size=args.pop_size,
            write_csv=not args.no_csv,
        )
        return

    policy = _build_policy_from_args(args, scenario, env_cfg, best_rule_cfg_path)
    resolved_eval_mode = (
        "mc_crn" if (use_mc and args.eval_mode == "deterministic") else args.eval_mode
    )
    evaluate_policy(
        policy=policy,
        scenario=scenario,
        env_cfg=env_cfg,
        seeds=seeds,
        policy_name=args.policy,
        scenario_name=args.scenario_name or scenario.name,
        checkpoint_path=args.checkpoint,
        write_csv=not args.no_csv,
        algo_name=args.algo_name or args.policy,
        eval_mode=resolved_eval_mode,
        run_dir=args.run_dir,
        results_dir=results_dir,
        obs_mode=args.obs_mode,
        perturbation=perturbation,
        enable_transit_obs_ext=bool(args.enable_transit_obs_ext),
        model_seed=args.model_seed,
        write_mc_csv=use_mc,
    )


if __name__ == "__main__":
    main()
