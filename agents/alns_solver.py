"""
[FILE_MANIFEST]
Algorithm       : Adaptive Large Neighborhood Search (ALNS)
Role            : Phase 1A 现代元启发式基准求解器（4 Destroy + 3 Repair + 独立阈值微调）
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/omw_aec_env.py
  - agents/base_metaheuristic.py, agents/meta_decoder.py
Dedicated Files :
  - agents/alns_solver.py
Outputs         :
  - results/{algo}_{ts}/checkpoints/best_genome.npy
  - results/{algo}_{ts}/logs/{convergence_curve.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

面向多产线/多塔吊扩展的自适应大邻域搜索（ALNS）求解器，共享 N+8 连续物理编码。
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from utils.dag_utils import build_dag_arrays


# 子进程级只读环境缓存（兼容 Windows spawn 多进程模式）
_ALNS_POOL_SCENARIO: Optional[ScenarioConfig] = None
_ALNS_POOL_ENV: Optional[OMWAECEnv] = None


def _init_alns_worker(scenario_dict: Dict[str, Any], env_cfg_dict: Dict[str, Any]) -> None:
    """在并行子进程启动时初始化一次复用的确定性 OMWAECEnv 实例。"""
    global _ALNS_POOL_SCENARIO, _ALNS_POOL_ENV
    _ALNS_POOL_SCENARIO = ScenarioConfig.model_validate(scenario_dict)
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
        _ALNS_POOL_SCENARIO,
    )
    _ALNS_POOL_ENV = OMWAECEnv(
        scenario=_ALNS_POOL_SCENARIO,
        cfg=det_cfg,
        obs_mode="mode_b",
        sync_scenario_cfg=False,
    )


def _eval_alns_worker(args: Tuple[np.ndarray, int]) -> Dict[str, Any]:
    """子进程黑盒评估单条 N+8 候选解向量。"""
    genome, eval_seed = args
    assert _ALNS_POOL_SCENARIO is not None and _ALNS_POOL_ENV is not None
    return evaluate_genome_deterministic(
        genome=genome,
        scenario=_ALNS_POOL_SCENARIO,
        eval_seed=eval_seed,
        env=_ALNS_POOL_ENV,
    )


class ALNSSolver(BaseMetaheuristicSolver):
    """4 Destroy + 3 Repair 自适应轮盘赌 + 独立概率 p_thresh=0.25 阈值微调 + SA 接收准则。"""

    DESTROY_NAMES: Tuple[str, ...] = (
        "random_destroy",
        "shaw_related_destroy",
        "changeover_hotspot_destroy",
        "bottleneck_slack_destroy",
    )
    REPAIR_NAMES: Tuple[str, ...] = (
        "mold_cluster_repair",
        "critical_branch_repair",
        "noisy_greedy_repair",
    )

    def __init__(
        self,
        max_iters: int = 200,
        time_limit_s: float = 180.0,
        n_workers: int = 1,
        eval_seed: int = 0,
        p_thresh: float = 0.25,
        segment_len: int = 20,
        reaction_factor: float = 0.20,
        sigma_best: float = 33.0,
        sigma_better: float = 13.0,
        sigma_accept: float = 9.0,
        sa_init_temp: float = 10000.0,
        sa_cooling: float = 0.97,
    ) -> None:
        super().__init__(
            max_iters=max_iters,
            time_limit_s=time_limit_s,
            n_workers=n_workers,
            eval_seed=eval_seed,
        )
        self.p_thresh = float(p_thresh)
        self.segment_len = max(5, int(segment_len))
        self.reaction_factor = float(reaction_factor)
        self.sigma_best = float(sigma_best)
        self.sigma_better = float(sigma_better)
        self.sigma_accept = float(sigma_accept)
        self.sa_init_temp = max(1.0, float(sa_init_temp))
        self.sa_cooling = float(sa_cooling)

    def _sample_destroy_size(self, n_items: int, rng: np.random.Generator) -> int:
        """动态破坏规模 q ~ U(max(2, floor(0.05*N)), min(30, floor(0.25*N)))。"""
        q_low = min(n_items, max(2, int(math.floor(0.05 * n_items))))
        q_high = min(n_items, max(q_low, min(30, int(math.floor(0.25 * n_items)))))
        if q_high <= q_low:
            return q_low
        return int(rng.integers(q_low, q_high + 1))

    # =========================================================================
    # 4 个 Destroy 算子
    # =========================================================================
    def _destroy_indices(
        self,
        op_idx: int,
        genome: np.ndarray,
        q: int,
        scenario: ScenarioConfig,
        descendants: np.ndarray,
        rng: np.random.Generator,
    ) -> List[int]:
        """根据轮盘赌选中的 Destroy 算子抽出 q 个待重排构件索引。"""
        n = scenario.n_items
        items = scenario.items
        q = min(n, max(1, q))

        if op_idx == 0:
            # 1. random_destroy: 均匀随机抽出 q 个构件
            return [int(x) for x in rng.choice(n, size=q, replace=False)]

        if op_idx == 1:
            # 2. shaw_related_destroy: 按同模具组与相近交期相关性成块抽出
            seed_it = int(rng.integers(0, n))
            seed_grp = scenario.mold_group_map[items[seed_it].mold_type]
            seed_due = float(items[seed_it].due_date)
            denom = max(float(scenario.t_deadline), 1.0)
            dists = []
            for i in range(n):
                grp_i = scenario.mold_group_map[items[i].mold_type]
                d_mold = 0.0 if grp_i == seed_grp else 1.0
                d_due = abs(float(items[i].due_date) - seed_due) / denom
                dists.append((d_mold + d_due + float(rng.uniform(0.0, 0.15)), i))
            dists.sort(key=lambda x: x[0])
            return [i for _, i in dists[:q]]

        if op_idx == 2:
            # 3. changeover_hotspot_destroy: 提取当前优先级序列中触发换模的热点段
            order = sorted(range(n), key=lambda i: (-float(genome[i]), i))
            hotspots: List[int] = []
            for pos in range(1, n):
                if items[order[pos]].mold_type != items[order[pos - 1]].mold_type:
                    hotspots.append(pos)
            if not hotspots:
                return [int(x) for x in rng.choice(n, size=q, replace=False)]
            center = int(rng.choice(hotspots))
            half = q // 2
            start = max(0, min(n - q, center - half))
            return order[start : start + q]

        # 4. bottleneck_slack_destroy: 提取高下游解锁/紧交期但在当前解排位靠后的瓶颈件
        order = sorted(range(n), key=lambda i: (-float(genome[i]), i))
        rank_norm = np.zeros(n, dtype=np.float64)
        for r, it_id in enumerate(order):
            rank_norm[it_id] = float(r) / float(max(n - 1, 1))
        denom = max(float(scenario.t_deadline), 1.0)
        scores = []
        for i in range(n):
            urg = (float(descendants[i]) / float(max(n, 1))) + (
                1.0 - float(items[i].due_date) / denom
            )
            bottleneck = urg * (0.5 + rank_norm[i]) + float(rng.uniform(0.0, 0.1))
            scores.append((-bottleneck, i))
        scores.sort(key=lambda x: x[0])
        return [i for _, i in scores[:q]]

    # =========================================================================
    # 3 个 Repair 算子 + 独立阈值微调
    # =========================================================================
    def _repair_genome(
        self,
        op_idx: int,
        genome: np.ndarray,
        removed: Sequence[int],
        scenario: ScenarioConfig,
        descendants: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """对被抽出的构件执行指定 Repair 算子并重新赋予连续优先级键。"""
        cand = genome.copy()
        n = scenario.n_items
        items = scenario.items
        if not removed:
            return cand

        # 收集被抽出槽位原有的优先级键池，按新排序重新分配以保持其余构件相对顺序稳定
        slot_keys = sorted([float(cand[i]) for i in removed], reverse=True)
        # 若原键过度集中，在 [lo, hi] 区间内微幅平滑展开
        if len(slot_keys) >= 2 and abs(slot_keys[0] - slot_keys[-1]) < 1e-4:
            lo = max(0.01, slot_keys[-1] - 0.05)
            hi = min(0.99, slot_keys[0] + 0.05)
            slot_keys = list(np.linspace(hi, lo, num=len(removed)))

        if op_idx == 0:
            # 1. mold_cluster_repair: 按模具组与子规格聚拢连续赋予优先级（促进批量减换模）
            ordered = sorted(
                removed,
                key=lambda i: (
                    int(scenario.mold_group_map[items[i].mold_type]),
                    int(items[i].mold_type),
                    float(items[i].due_date),
                    i,
                ),
            )
            # 随机选取插入锚点（让同模聚拢块整体贴近该锚点优先级区间）
            anchor = float(rng.uniform(0.10, 0.90))
            span = min(0.18, 0.03 * len(ordered))
            new_keys = np.linspace(
                min(0.99, anchor + span), max(0.01, anchor - span), num=len(ordered)
            )
            for item_id, key_val in zip(ordered, new_keys):
                cand[item_id] = float(key_val)
            return cand

        if op_idx == 1:
            # 2. critical_branch_repair: 按 DAG 下游解锁权重与交期紧迫度降序重排
            denom = max(float(scenario.t_deadline), 1.0)
            ordered = sorted(
                removed,
                key=lambda i: (
                    -(
                        0.6 * float(descendants[i]) / float(max(n, 1))
                        + 0.4 * (1.0 - float(items[i].due_date) / denom)
                    ),
                    i,
                ),
            )
            for item_id, key_val in zip(ordered, slot_keys):
                cand[item_id] = float(np.clip(key_val, 0.0, 1.0))
            return cand

        # 3. noisy_greedy_repair: 在关键路径交期排序基础上叠加可控随机扰动防早熟
        denom = max(float(scenario.t_deadline), 1.0)
        ordered = sorted(
            removed,
            key=lambda i: (
                float(items[i].due_date) / denom
                - 0.3 * float(descendants[i]) / float(max(n, 1))
                + float(rng.normal(0.0, 0.08)),
                i,
            ),
        )
        for item_id, key_val in zip(ordered, slot_keys):
            cand[item_id] = float(
                np.clip(key_val + rng.normal(0.0, 0.02), 0.0, 1.0)
            )
        return cand

    def _maybe_perturb_threshold(
        self, genome: np.ndarray, n_items: int, rng: np.random.Generator
    ) -> np.ndarray:
        """独立于 4+3 轮盘赌之外，以独立概率 p_thresh=0.25 执行单维物理阈值高斯微调。"""
        if rng.random() >= self.p_thresh:
            return genome
        out = genome.copy()
        d_idx = int(rng.integers(0, NUM_THRESH_GENES))
        out[n_items + d_idx] = float(
            np.clip(out[n_items + d_idx] + rng.normal(0.0, 0.10), 0.0, 1.0)
        )
        return out

    @staticmethod
    def _roulette_select(weights: np.ndarray, rng: np.random.Generator) -> int:
        """按自适应权重执行轮盘赌采样算子索引。"""
        probs = weights / float(np.sum(weights))
        return int(rng.choice(len(weights), p=probs))

    def solve(
        self,
        scenario: ScenarioConfig,
        env_cfg: Optional[EnvConfig] = None,
        seed: int = 0,
    ) -> SolveResult:
        """运行自适应大邻域搜索，满足迭代上限或时间上限即安全返回最优解。"""
        t_start = time.perf_counter()
        rng = np.random.default_rng(seed)
        n_items = scenario.n_items
        _, _, descendants = build_dag_arrays(n_items, scenario.edges)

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

        print(
            f"[ALNS] seed={seed} 启动搜索 ({scenario.name}): "
            f"max_iters={self.max_iters}, time_limit={self.time_limit_s:.0f}s, "
            f"workers={self.n_workers}",
            flush=True,
        )
        pool: Optional[ProcessPoolExecutor] = None
        if self.n_workers > 1:
            pool = ProcessPoolExecutor(
                max_workers=self.n_workers,
                initializer=_init_alns_worker,
                initargs=(scenario.model_dump(), asdict(det_cfg)),
            )

        def _eval_batch(genomes: List[np.ndarray]) -> List[Dict[str, Any]]:
            if pool is not None:
                tasks = [(g, self.eval_seed) for g in genomes]
                return list(pool.map(_eval_alns_worker, tasks))
            return [
                evaluate_genome_deterministic(
                    genome=g, scenario=scenario, eval_seed=self.eval_seed, env=main_env
                )
                for g in genomes
            ]

        n_d = len(self.DESTROY_NAMES)
        n_r = len(self.REPAIR_NAMES)
        d_weights = np.ones(n_d, dtype=np.float64)
        r_weights = np.ones(n_r, dtype=np.float64)
        d_scores = np.zeros(n_d, dtype=np.float64)
        r_scores = np.zeros(n_r, dtype=np.float64)
        d_uses = np.zeros(n_d, dtype=np.float64)
        r_uses = np.zeros(n_r, dtype=np.float64)

        history: List[Dict[str, Any]] = []
        stop_reason = "max_iters"
        it = 0
        last_log_t = t_start
        interrupted = False

        try:
            # 评估 3 组热启动初始解，选取最优者作为 ALNS 起点
            init_genomes = build_heuristic_seed_genomes(scenario)
            init_evals = _eval_batch(init_genomes)
            best_init_idx = min(
                range(len(init_genomes)), key=lambda i: init_evals[i]["fitness"]
            )
            curr_genome = init_genomes[best_init_idx].copy()
            curr_eval = dict(init_evals[best_init_idx])
            best_genome = curr_genome.copy()
            best_eval = dict(curr_eval)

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
                f"[ALNS] seed={seed} | iter=0/{self.max_iters} | "
                f"elapsed={time.perf_counter() - t_start:.1f}s/{self.time_limit_s:.0f}s | "
                f"best_tpc={best_eval['tpc']:.2f} | comp={best_eval['completion_rate']*100:.0f}%",
                flush=True,
            )
            last_log_t = time.perf_counter()

            temp = self.sa_init_temp
            batch_sz = max(1, self.n_workers)

            while not self.is_budget_exceeded(t_start, it):
                it += 1
                batch_ops: List[Tuple[int, int]] = []
                batch_cands: List[np.ndarray] = []

                for _ in range(batch_sz):
                    d_op = self._roulette_select(d_weights, rng)
                    r_op = self._roulette_select(r_weights, rng)
                    q = self._sample_destroy_size(n_items, rng)
                    removed = self._destroy_indices(
                        d_op, curr_genome, q, scenario, descendants, rng
                    )
                    cand_g = self._repair_genome(
                        r_op, curr_genome, removed, scenario, descendants, rng
                    )
                    cand_g = self._maybe_perturb_threshold(cand_g, n_items, rng)
                    batch_ops.append((d_op, r_op))
                    batch_cands.append(cand_g)

                batch_evals = _eval_batch(batch_cands)

                # 统计批内算子得分并取最优候选执行 SA 接收判定
                best_b_idx = min(
                    range(len(batch_evals)), key=lambda i: batch_evals[i]["fitness"]
                )
                for b_i, (d_op, r_op) in enumerate(batch_ops):
                    d_uses[d_op] += 1.0
                    r_uses[r_op] += 1.0
                    c_fit = float(batch_evals[b_i]["fitness"])
                    if c_fit < float(best_eval["fitness"]) - 1e-6:
                        d_scores[d_op] += self.sigma_best
                        r_scores[r_op] += self.sigma_best
                    elif c_fit < float(curr_eval["fitness"]) - 1e-6:
                        d_scores[d_op] += self.sigma_better
                        r_scores[r_op] += self.sigma_better

                sel_d, sel_r = batch_ops[best_b_idx]
                sel_g = batch_cands[best_b_idx]
                sel_eval = batch_evals[best_b_idx]
                delta = float(sel_eval["fitness"]) - float(curr_eval["fitness"])

                improved = False
                if delta <= 0.0:
                    curr_genome = sel_g.copy()
                    curr_eval = dict(sel_eval)
                    if float(sel_eval["fitness"]) < float(best_eval["fitness"]) - 1e-6:
                        best_genome = sel_g.copy()
                        best_eval = dict(sel_eval)
                        improved = True
                elif rng.random() < math.exp(-delta / max(temp, 1e-6)):
                    curr_genome = sel_g.copy()
                    curr_eval = dict(sel_eval)
                    d_scores[sel_d] += self.sigma_accept
                    r_scores[sel_r] += self.sigma_accept

                # 分段自适应更新 Destroy / Repair 轮盘赌权重
                if it % self.segment_len == 0:
                    for k in range(n_d):
                        if d_uses[k] > 0:
                            avg_s = d_scores[k] / d_uses[k]
                            d_weights[k] = max(
                                0.1,
                                (1.0 - self.reaction_factor) * d_weights[k]
                                + self.reaction_factor * avg_s,
                            )
                    for k in range(n_r):
                        if r_uses[k] > 0:
                            avg_s = r_scores[k] / r_uses[k]
                            r_weights[k] = max(
                                0.1,
                                (1.0 - self.reaction_factor) * r_weights[k]
                                + self.reaction_factor * avg_s,
                            )
                    d_scores.fill(0.0)
                    r_scores.fill(0.0)
                    d_uses.fill(0.0)
                    r_uses.fill(0.0)

                temp = max(10.0, temp * self.sa_cooling)
                now_t = time.perf_counter()
                history.append(
                    {
                        "iter": it,
                        "elapsed_s": round(now_t - t_start, 4),
                        "best_tpc": float(best_eval["tpc"]),
                        "best_fitness": float(best_eval["fitness"]),
                        "completion_rate": float(best_eval["completion_rate"]),
                    }
                )
                if improved or (now_t - last_log_t) >= 5.0:
                    print(
                        f"[ALNS] seed={seed} | iter={it}/{self.max_iters} | "
                        f"elapsed={now_t - t_start:.1f}s/{self.time_limit_s:.0f}s | "
                        f"best_tpc={best_eval['tpc']:.2f} | comp={best_eval['completion_rate']*100:.0f}%",
                        flush=True,
                    )
                    last_log_t = now_t

            if (time.perf_counter() - t_start) >= self.time_limit_s and it < self.max_iters:
                stop_reason = "time_limit"
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=not interrupted, cancel_futures=interrupted)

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
                "algo": "alns",
                "seed": int(seed),
                "iterations": it,
                "stop_reason": stop_reason,
                "destroy_weights": [round(float(w), 4) for w in d_weights],
                "repair_weights": [round(float(w), 4) for w in r_weights],
            },
        )
