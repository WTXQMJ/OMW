"""
[FILE_MANIFEST]
Algorithm       : Memetic Genetic Algorithm (BRKGA + SA Local Search)
Role            : Phase 1A 现代元启发式基准求解器（共享 N+8 连续物理编码）
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/omw_aec_env.py
  - agents/base_metaheuristic.py, agents/meta_decoder.py
Dedicated Files :
  - agents/memetic_ga.py
Outputs         :
  - results/{algo}_{ts}/checkpoints/best_genome.npy
  - results/{algo}_{ts}/logs/{convergence_curve.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

基于精英偏置随机键（BRKGA）与模拟退火局部精修（Memetic SA）的现代模因遗传算法求解器。
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from agents.base_metaheuristic import (
    BaseMetaheuristicSolver,
    SolveResult,
    evaluate_genome_deterministic,
)
from agents.meta_decoder import (
    NUM_THRESH_GENES,
    MetaHeuristicPolicy,
    build_heuristic_seed_genomes,
)
from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig, apply_scenario_cost_rates
from env_wrappers.omw_aec_env import OMWAECEnv


# 子进程级只读环境缓存（兼容 Windows spawn 多进程模式）
_POOL_SCENARIO: Optional[ScenarioConfig] = None
_POOL_ENV: Optional[OMWAECEnv] = None


def _init_ga_worker(scenario_dict: Dict[str, Any], env_cfg_dict: Dict[str, Any]) -> None:
    """在每个并行子进程启动时初始化一次复用的确定性 OMWAECEnv 实例。"""
    global _POOL_SCENARIO, _POOL_ENV
    _POOL_SCENARIO = ScenarioConfig.model_validate(scenario_dict)
    raw_cfg = EnvConfig(**env_cfg_dict)
    det_cfg = apply_scenario_cost_rates(
        replace(
            raw_cfg,
            alpha_init=0.0,
            enable_mask_annealing=False,
            soft_mask_anneal_end=0.0,
            enable_invariants=False,
            enable_trace=False,
        ),
        _POOL_SCENARIO,
    )
    _POOL_ENV = OMWAECEnv(
        scenario=_POOL_SCENARIO, cfg=det_cfg, obs_mode="mode_b", sync_scenario_cfg=False
    )


def _eval_ga_worker(args: Tuple[np.ndarray, int]) -> Dict[str, Any]:
    """子进程黑盒评估单条 N+8 染色体。"""
    genome, eval_seed = args
    assert _POOL_SCENARIO is not None and _POOL_ENV is not None
    return evaluate_genome_deterministic(
        genome=genome,
        scenario=_POOL_SCENARIO,
        eval_seed=eval_seed,
        env=_POOL_ENV,
    )


class MemeticGASolver(BaseMetaheuristicSolver):
    """精英偏置随机键模因遗传算法（Top 20% 精英、Bottom 15% 移民、Top-2 SA 局部精修）。"""

    def __init__(
        self,
        pop_size: int = 36,
        elite_ratio: float = 0.20,
        mutant_ratio: float = 0.15,
        stagnation_mutant_ratio: float = 0.30,
        stagnation_gens: int = 10,
        elite_inherit_prob: float = 0.70,
        local_search_top_k: int = 2,
        local_search_steps: int = 6,
        sa_init_temp: float = 5000.0,
        sa_cooling: float = 0.92,
        max_iters: int = 80,
        time_limit_s: float = 180.0,
        n_workers: int = 1,
        eval_seed: int = 0,
    ) -> None:
        super().__init__(
            max_iters=max_iters,
            time_limit_s=time_limit_s,
            n_workers=n_workers,
            eval_seed=eval_seed,
        )
        self.pop_size = max(6, int(pop_size))
        self.elite_ratio = float(elite_ratio)
        self.mutant_ratio = float(mutant_ratio)
        self.stagnation_mutant_ratio = float(stagnation_mutant_ratio)
        self.stagnation_gens = max(2, int(stagnation_gens))
        self.elite_inherit_prob = float(elite_inherit_prob)
        self.local_search_top_k = max(1, int(local_search_top_k))
        self.local_search_steps = max(0, int(local_search_steps))
        self.sa_init_temp = max(1.0, float(sa_init_temp))
        self.sa_cooling = float(sa_cooling)

    def _neighbor_move(
        self, genome: np.ndarray, n_items: int, rng: np.random.Generator
    ) -> np.ndarray:
        """生成轻量局部精修邻域解：50% PA 优先级对调/前移，50% 单维物理阈值高斯微调。"""
        cand = genome.copy()
        if rng.random() < 0.5 and n_items >= 2:
            if rng.random() < 0.5:
                i, j = rng.choice(n_items, size=2, replace=False)
                cand[i], cand[j] = cand[j], cand[i]
            else:
                # 随机前移：将构件 i 的优先级提升到构件 j 之上
                i, j = rng.choice(n_items, size=2, replace=False)
                cand[i] = float(np.clip(cand[j] + rng.uniform(0.01, 0.08), 0.0, 1.0))
        else:
            t_idx = int(rng.integers(0, NUM_THRESH_GENES))
            cand[n_items + t_idx] = float(
                np.clip(cand[n_items + t_idx] + rng.normal(0.0, 0.08), 0.0, 1.0)
            )
        return cand

    def _local_search_sa(
        self,
        start_genome: np.ndarray,
        start_eval: Dict[str, Any],
        scenario: ScenarioConfig,
        env: OMWAECEnv,
        rng: np.random.Generator,
        temp: float,
        t_start: float,
        gen_idx: int,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """对精英个体执行轻量模拟退火邻域精修，确保不丢失最优解。"""
        curr_g = start_genome.copy()
        curr_res = dict(start_eval)
        best_g = start_genome.copy()
        best_res = dict(start_eval)

        for _ in range(self.local_search_steps):
            if self.is_budget_exceeded(t_start, gen_idx):
                break
            cand_g = self._neighbor_move(curr_g, scenario.n_items, rng)
            cand_res = evaluate_genome_deterministic(
                genome=cand_g, scenario=scenario, eval_seed=self.eval_seed, env=env
            )
            delta = float(cand_res["fitness"]) - float(curr_res["fitness"])
            if delta <= 0.0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
                curr_g = cand_g
                curr_res = cand_res
            if float(cand_res["fitness"]) < float(best_res["fitness"]):
                best_g = cand_g
                best_res = cand_res

        return best_g, best_res

    def solve(
        self,
        scenario: ScenarioConfig,
        env_cfg: Optional[EnvConfig] = None,
        seed: int = 0,
    ) -> SolveResult:
        """运行 BRKGA + Memetic SA 进化搜索，满足迭代或时间上限即安全返回最优解。"""
        t_start = time.perf_counter()
        rng = np.random.default_rng(seed)
        n_items = scenario.n_items
        dim = n_items + NUM_THRESH_GENES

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
        main_env = OMWAECEnv(
            scenario=scenario, cfg=det_cfg, obs_mode="mode_b", sync_scenario_cfg=False
        )

        # 第 0 代：注入 EDD / SPT / 同模成组 3 类热启动个体 + 随机个体
        print(
            f"[MemeticGA] seed={seed} 启动搜索 ({scenario.name}): "
            f"pop={self.pop_size}, max_iters={self.max_iters}, "
            f"time_limit={self.time_limit_s:.0f}s, workers={self.n_workers}",
            flush=True,
        )
        seed_genomes = build_heuristic_seed_genomes(scenario)
        population: List[np.ndarray] = [
            g.copy() for g in seed_genomes[: self.pop_size]
        ]
        while len(population) < self.pop_size:
            population.append(rng.uniform(0.0, 1.0, size=dim))

        pool: Optional[ProcessPoolExecutor] = None
        if self.n_workers > 1:
            pool = ProcessPoolExecutor(
                max_workers=self.n_workers,
                initializer=_init_ga_worker,
                initargs=(scenario.model_dump(), asdict(det_cfg)),
            )

        def _eval_batch(genomes: List[np.ndarray]) -> List[Dict[str, Any]]:
            if pool is not None:
                tasks = [(g, self.eval_seed) for g in genomes]
                return list(pool.map(_eval_ga_worker, tasks))
            return [
                evaluate_genome_deterministic(
                    genome=g, scenario=scenario, eval_seed=self.eval_seed, env=main_env
                )
                for g in genomes
            ]

        history: List[Dict[str, Any]] = []
        best_genome = population[0].copy()
        best_eval: Optional[Dict[str, Any]] = None
        no_improve_gens = 0
        stop_reason = "max_iters"
        gen = 0
        last_log_t = t_start
        interrupted = False

        try:
            evals = _eval_batch(population)
            order = sorted(range(len(population)), key=lambda i: evals[i]["fitness"])
            population = [population[i] for i in order]
            evals = [evals[i] for i in order]
            best_genome = population[0].copy()
            best_eval = dict(evals[0])

            history.append(
                {
                    "iter": 0,
                    "elapsed_s": round(time.perf_counter() - t_start, 4),
                    "best_tpc": float(best_eval["tpc"]),
                    "best_fitness": float(best_eval["fitness"]),
                    "completion_rate": float(best_eval["completion_rate"]),
                }
            )
            print(
                f"[MemeticGA] seed={seed} | gen=0/{self.max_iters} | "
                f"elapsed={time.perf_counter() - t_start:.1f}s/{self.time_limit_s:.0f}s | "
                f"best_tpc={best_eval['tpc']:.2f} | comp={best_eval['completion_rate']*100:.0f}%",
                flush=True,
            )
            last_log_t = time.perf_counter()

            n_elite = max(2, int(round(self.pop_size * self.elite_ratio)))
            temp = self.sa_init_temp

            while not self.is_budget_exceeded(t_start, gen):
                gen += 1
                # 连续停滞 >= stagnation_gens 代时临时提升随机移民比例至 30%
                cur_mut_ratio = (
                    self.stagnation_mutant_ratio
                    if no_improve_gens >= self.stagnation_gens
                    else self.mutant_ratio
                )
                n_mutants = max(1, int(round(self.pop_size * cur_mut_ratio)))
                n_mutants = min(n_mutants, self.pop_size - n_elite)
                n_offspring = self.pop_size - n_elite - n_mutants

                elites = [population[i].copy() for i in range(n_elite)]
                elite_evals = [evals[i] for i in range(n_elite)]
                non_elites = population[n_elite:] if len(population) > n_elite else elites

                new_candidates: List[np.ndarray] = []
                for _ in range(n_offspring):
                    p_e = elites[int(rng.integers(0, len(elites)))]
                    p_n = non_elites[int(rng.integers(0, len(non_elites)))]
                    choose_e = rng.random(dim) < self.elite_inherit_prob
                    child = np.where(choose_e, p_e, p_n)
                    # 对 5% 基因位施加轻量高斯扰动防早熟
                    mut_mask = rng.random(dim) < 0.05
                    if np.any(mut_mask):
                        child = child.copy()
                        child[mut_mask] = np.clip(
                            child[mut_mask] + rng.normal(0.0, 0.05, size=int(np.sum(mut_mask))),
                            0.0,
                            1.0,
                        )
                    new_candidates.append(child)

                for _ in range(n_mutants):
                    new_candidates.append(rng.uniform(0.0, 1.0, size=dim))

                cand_evals = _eval_batch(new_candidates)
                population = elites + new_candidates
                evals = elite_evals + cand_evals

                order = sorted(range(len(population)), key=lambda i: evals[i]["fitness"])
                population = [population[i] for i in order]
                evals = [evals[i] for i in order]

                # Memetic SA 局部精修：每代对 Top-K 精英执行轻量邻域搜索
                for k_idx in range(min(self.local_search_top_k, len(population))):
                    if self.is_budget_exceeded(t_start, gen):
                        break
                    ref_g, ref_res = self._local_search_sa(
                        start_genome=population[k_idx],
                        start_eval=evals[k_idx],
                        scenario=scenario,
                        env=main_env,
                        rng=rng,
                        temp=temp,
                        t_start=t_start,
                        gen_idx=gen,
                    )
                    if float(ref_res["fitness"]) < float(evals[k_idx]["fitness"]):
                        population[k_idx] = ref_g
                        evals[k_idx] = ref_res

                order = sorted(range(len(population)), key=lambda i: evals[i]["fitness"])
                population = [population[i] for i in order]
                evals = [evals[i] for i in order]

                improved = False
                if float(evals[0]["fitness"]) < float(best_eval["fitness"]) - 1e-6:
                    best_genome = population[0].copy()
                    best_eval = dict(evals[0])
                    no_improve_gens = 0
                    improved = True
                else:
                    no_improve_gens += 1

                temp = max(10.0, temp * self.sa_cooling)
                now_t = time.perf_counter()
                history.append(
                    {
                        "iter": gen,
                        "elapsed_s": round(now_t - t_start, 4),
                        "best_tpc": float(best_eval["tpc"]),
                        "best_fitness": float(best_eval["fitness"]),
                        "completion_rate": float(best_eval["completion_rate"]),
                    }
                )
                if improved or (now_t - last_log_t) >= 5.0:
                    print(
                        f"[MemeticGA] seed={seed} | gen={gen}/{self.max_iters} | "
                        f"elapsed={now_t - t_start:.1f}s/{self.time_limit_s:.0f}s | "
                        f"best_tpc={best_eval['tpc']:.2f} | comp={best_eval['completion_rate']*100:.0f}%",
                        flush=True,
                    )
                    last_log_t = now_t

            if (time.perf_counter() - t_start) >= self.time_limit_s and gen < self.max_iters:
                stop_reason = "time_limit"
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=not interrupted, cancel_futures=interrupted)

        assert best_eval is not None
        search_time_s = time.perf_counter() - t_start
        best_policy = MetaHeuristicPolicy(
            genome=best_genome, n_items=n_items, k_window=det_cfg.k_window
        )
        return SolveResult(
            best_policy=best_policy,
            best_genome=best_genome,
            best_tpc=float(best_eval["tpc"]),
            completion_rate=float(best_eval["completion_rate"]),
            convergence_history=history,
            search_time_s=float(search_time_s),
            inference_time_s=float(best_eval["inference_time_s"]),
            makespan_h=float(best_eval["makespan_h"]),
            cost_breakdown=dict(best_eval["cost_breakdown"]),
            metadata={
                "algo": "memetic_ga",
                "seed": int(seed),
                "generations": gen,
                "stop_reason": stop_reason,
                "pop_size": self.pop_size,
            },
        )
