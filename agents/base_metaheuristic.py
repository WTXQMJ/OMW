"""现代元启发式求解器抽象基类、统一求解结果数据结构与确定性黑盒评估工具。"""

from abc import ABC, abstractmethod
import csv
from dataclasses import dataclass, field, replace
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from agents.base_policy import BasePolicy
from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig, apply_scenario_cost_rates
from env.des_engine import DeadlockError
from env_wrappers.omw_aec_env import OMWAECEnv


INFEASIBLE_PENALTY: float = 1e9


@dataclass
class SolveResult:
    """Memetic GA 与 ALNS 统一返回的求解结果载体。"""

    best_policy: BasePolicy
    best_genome: np.ndarray
    best_tpc: float
    completion_rate: float
    convergence_history: List[Dict[str, Any]]
    search_time_s: float
    inference_time_s: float
    makespan_h: float = 0.0
    cost_breakdown: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


def compute_penalized_fitness(tpc: float, completion_rate: float) -> float:
    """计算绝对可行性适应度：未 100% 完工时附加不可跨越罚项 1e9。"""
    return float(tpc) if completion_rate >= 1.0 else float(tpc) + INFEASIBLE_PENALTY


def evaluate_genome_deterministic(
    genome: np.ndarray,
    scenario: ScenarioConfig,
    env_cfg: Optional[EnvConfig] = None,
    eval_seed: int = 0,
    env: Optional[OMWAECEnv] = None,
) -> Dict[str, Any]:
    """在确定性物理口径（alpha=0, soft_mask=False）下黑盒评估一条 N+8 解向量。"""
    from agents.meta_decoder import MetaHeuristicPolicy

    if env is None:
        base_cfg = env_cfg if env_cfg is not None else EnvConfig()
        det_cfg = apply_scenario_cost_rates(
            replace(
                base_cfg,
                alpha_init=0.0,
                enable_mask_annealing=False,
                soft_mask_anneal_end=0.0,
                enable_invariants=False,
                enable_trace=False,
            ),
            scenario,
        )
        run_env = OMWAECEnv(
            scenario=scenario, cfg=det_cfg, obs_mode="mode_b", sync_scenario_cfg=False
        )
    else:
        run_env = env

    policy = MetaHeuristicPolicy(
        genome=genome,
        n_items=scenario.n_items,
        k_window=run_env.cfg.k_window,
    )
    policy.bind_env(run_env)
    policy.reset_episode()

    t0 = time.perf_counter()
    try:
        ag, obs, mask, info = run_env.reset_async(seed=int(eval_seed), progress=1.0)
        while ag is not None:
            assert obs is not None and mask is not None
            act = policy.select_action(ag, obs, mask, deterministic=True)
            ag, _, info = run_env.step_async(ag, act)
            obs = info["next_obs"]
            mask = info["next_mask"]
    except DeadlockError:
        # 变异基因触发物理拥堵死锁视为不可行解，直接赋予未完工大罚项（+1e9）淘汰
        infer_s = time.perf_counter() - t0
        cur_tpc = float(getattr(run_env.engine, "total_cost", 0.0))
        cur_t = float(getattr(run_env.engine.state, "t_now", 0.0))
        bd = getattr(run_env.engine, "cost_breakdown", {})
        return {
            "tpc": cur_tpc,
            "fitness": compute_penalized_fitness(cur_tpc, 0.0),
            "completion_rate": 0.0,
            "makespan_h": cur_t,
            "inference_time_s": float(infer_s),
            "cost_breakdown": {k: float(v) for k, v in bd.items()},
            "trunc_fail_penalty": float(
                getattr(run_env.engine, "trunc_fail_penalty", 0.0)
            ),
        }
    infer_s = time.perf_counter() - t0

    tpc = float(info["total_cost"])
    is_comp = bool(info["terminated"]) and not bool(info["is_max_time_fail"])
    comp_rate = 1.0 if is_comp else 0.0
    return {
        "tpc": tpc,
        "fitness": compute_penalized_fitness(tpc, comp_rate),
        "completion_rate": comp_rate,
        "makespan_h": float(info["t_now"]),
        "inference_time_s": float(infer_s),
        "cost_breakdown": {k: float(v) for k, v in info["cost_breakdown"].items()},
        "trunc_fail_penalty": float(info["trunc_fail_penalty"]),
    }


def save_genome(genome: np.ndarray, path: Union[str, Path]) -> Path:
    """将最优 N+8 解向量保存为 .npy 文件（供 Phase 3 静态随机对比复测）。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, np.asarray(genome, dtype=np.float64))
    return dst


def load_genome(path: Union[str, Path]) -> np.ndarray:
    """从 .npy 文件加载 N+8 解向量。"""
    return np.asarray(np.load(Path(path)), dtype=np.float64)


def save_convergence_csv(
    history: Sequence[Dict[str, Any]], path: Union[str, Path]
) -> Path:
    """将元启发式迭代收敛轨迹导出为 UTF-8 CSV 文件。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        list(history[0].keys())
        if history
        else ["iter", "elapsed_s", "best_tpc", "best_fitness", "completion_rate"]
    )
    with dst.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)
    return dst


class BaseMetaheuristicSolver(ABC):
    """支持迭代上限与时间上限双停止条件的现代元启发式求解器基类。"""

    def __init__(
        self,
        max_iters: int = 100,
        time_limit_s: float = 180.0,
        n_workers: int = 1,
        eval_seed: int = 0,
    ) -> None:
        self.max_iters = max(1, int(max_iters))
        self.time_limit_s = max(0.1, float(time_limit_s))
        self.n_workers = max(1, int(n_workers))
        self.eval_seed = int(eval_seed)

    def is_budget_exceeded(self, start_time: float, current_iter: int) -> bool:
        """双停止条件判定：迭代次数或墙钟耗时任一先达上限即安全停止。"""
        if current_iter >= self.max_iters:
            return True
        return (time.perf_counter() - start_time) >= self.time_limit_s

    @abstractmethod
    def solve(
        self,
        scenario: ScenarioConfig,
        env_cfg: Optional[EnvConfig] = None,
        seed: int = 0,
    ) -> SolveResult:
        """在指定算例与随机种子下搜索最优 N+8 解向量并返回 SolveResult。"""
