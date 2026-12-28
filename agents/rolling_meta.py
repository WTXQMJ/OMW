# [FILE_MANIFEST]
# 模块定位：事件触发限时滚动重搜（Rolling GA / Rolling ALNS）与事后全知离线最优（Hindsight Oracle）
# 核心接口：RollingMetaPolicy(BasePolicy)、HindsightOracleSolver.solve_episode / solve_batch_parallel
# 依赖关系：依赖 agents/meta_decoder.py、env_wrappers/starvation_engine.py（save_state / clone_from_snapshot），零侵入 env/

"""限时滚动重优化元启发式基线（Rolling GA/ALNS）与事后全知离线最优求解器（Hindsight Oracle）。"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from agents.base_policy import BasePolicy
from agents.meta_decoder import MetaHeuristicPolicy, NUM_THRESH_GENES
from config.env_config import EnvConfig
from config.perturbation_schema import PerturbationConfig
from config.scenario_schema import ScenarioConfig
from env_wrappers.stochastic_engine import make_omw_env


def _eval_genome_from_snapshot(
    base_env: Any,
    snapshot: Dict[str, Any],
    genome: np.ndarray,
    n_items: int,
    k_window: int,
) -> float:
    """在确定性未来克隆副本上解码评估单个 N+8 基因，返回终局总成本 TPC。"""
    c_env = base_env.clone_from_snapshot(snapshot, seed=0, force_deterministic=True)
    pol = MetaHeuristicPolicy(genome=genome, n_items=n_items, k_window=k_window)
    pol.bind_env(c_env)
    ag = c_env.current_agent
    obs = c_env.current_obs
    mask = c_env.current_mask
    while ag is not None:
        act = pol.select_action(ag, obs, mask, deterministic=True)
        ag, _, _ = c_env.step(ag, act)
        if ag is not None:
            obs, mask = c_env.current_obs, c_env.current_mask
    return float(c_env.engine.total_cost)


def _search_genome_time_limited(
    eval_fn,
    init_genome: np.ndarray,
    mode: str,
    time_limit_s: float,
    seed: int = 0,
    pop_size: int = 16,
) -> Tuple[np.ndarray, float, int]:
    """在严格时间上限内以 init_genome 为热启动执行 GA 或 ALNS 局部重搜索。"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    dim = len(init_genome)
    best_g = np.clip(init_genome.copy(), 0.0, 1.0)
    best_tpc = float(eval_fn(best_g))
    n_evals = 1

    if mode == "alns":
        cur_g, cur_tpc = best_g.copy(), best_tpc
        temp = max(best_tpc * 0.02, 1000.0)
        while (time.perf_counter() - t0) < time_limit_s:
            cand = cur_g.copy()
            # 破坏-修复：随机扰动 10%~25% 基因位或阈值段
            k_mut = max(2, int(dim * float(rng.uniform(0.10, 0.25))))
            idxs = rng.choice(dim, size=k_mut, replace=False)
            cand[idxs] = np.clip(cand[idxs] + rng.normal(0.0, 0.2, size=k_mut), 0.0, 1.0)
            tpc = float(eval_fn(cand))
            n_evals += 1
            if tpc < best_tpc:
                best_g, best_tpc = cand.copy(), tpc
                cur_g, cur_tpc = cand.copy(), tpc
            elif tpc < cur_tpc or rng.random() < np.exp(-(tpc - cur_tpc) / max(temp, 1.0)):
                cur_g, cur_tpc = cand.copy(), tpc
            temp *= 0.97
        return best_g, best_tpc, n_evals

    # 默认 GA：精英保留 + 均匀交叉 + 高斯变异
    pop = [best_g.copy()]
    for _ in range(max(4, pop_size - 1)):
        if (time.perf_counter() - t0) >= time_limit_s:
            break
        mut = np.clip(best_g + rng.normal(0.0, 0.18, size=dim), 0.0, 1.0)
        pop.append(mut)
    scores = [best_tpc]
    for g in pop[1:]:
        if (time.perf_counter() - t0) >= time_limit_s:
            scores.append(float("inf"))
            continue
        sc = float(eval_fn(g))
        n_evals += 1
        scores.append(sc)
        if sc < best_tpc:
            best_g, best_tpc = g.copy(), sc

    while (time.perf_counter() - t0) < time_limit_s and len(pop) >= 2:
        order = np.argsort(scores)
        p1, p2 = pop[int(order[0])], pop[int(order[min(1, len(order) - 1)])]
        mask_c = rng.random(dim) < 0.5
        child = np.where(mask_c, p1, p2)
        m_idx = rng.random(dim) < 0.15
        child[m_idx] = np.clip(child[m_idx] + rng.normal(0.0, 0.2, size=int(np.sum(m_idx))), 0.0, 1.0)
        sc = float(eval_fn(child))
        n_evals += 1
        if sc < best_tpc:
            best_g, best_tpc = child.copy(), sc
        worst = int(order[-1])
        if sc < scores[worst]:
            pop[worst] = child
            scores[worst] = sc
    return best_g, best_tpc, n_evals


class RollingMetaPolicy(BasePolicy):
    """事件触发限时滚动重搜策略（Rolling GA / Rolling ALNS），兼容 BasePolicy 评测接口。"""

    def __init__(
        self,
        n_items: int,
        k_window: int = 5,
        mode: str = "ga",
        init_genome: Optional[np.ndarray] = None,
        reopt_time_limit_s: float = 5.0,
        min_reopt_interval_h: float = 24.0,
        slack_trigger_threshold: float = -0.20,
        seed: int = 0,
    ) -> None:
        self.n_items = int(n_items)
        self.k_window = int(k_window)
        self.mode = mode.lower()
        self.reopt_time_limit_s = float(reopt_time_limit_s)
        self.min_reopt_interval_h = float(min_reopt_interval_h)
        self.slack_trigger_threshold = float(slack_trigger_threshold)
        self.seed = int(seed)

        dim = self.n_items + NUM_THRESH_GENES
        self._base_genome = (
            np.clip(np.asarray(init_genome, dtype=np.float64).reshape(-1), 0.0, 1.0)
            if init_genome is not None
            else np.full(dim, 0.5, dtype=np.float64)
        )
        self.current_genome = self._base_genome.copy()
        self._decoder = MetaHeuristicPolicy(self.current_genome, self.n_items, self.k_window)
        self._env_ref: Optional[Any] = None

        # 触发状态与在线重调度耗时统计
        self._last_rework_count: int = 0
        self._last_reopt_t: float = -1e9
        self.reopt_count: int = 0
        self.total_reopt_time_s: float = 0.0
        self.max_single_reopt_s: float = 0.0

    def reset_episode(self) -> None:
        """每局开始重置基因与触发计数器。"""
        self.current_genome = self._base_genome.copy()
        self._decoder = MetaHeuristicPolicy(self.current_genome, self.n_items, self.k_window)
        if self._env_ref is not None:
            self._decoder.bind_env(self._env_ref)
        self._last_rework_count = 0
        self._last_reopt_t = -1e9
        self.reopt_count = 0
        self.total_reopt_time_s = 0.0
        self.max_single_reopt_s = 0.0

    def bind_env(self, env: Any) -> None:
        """绑定只读/快照环境引用。"""
        self._env_ref = env
        self._decoder.bind_env(env)

    def _should_reoptimize(self, base_env: Any) -> bool:
        """检测到新增质检报废或 S 曲线严重滞后（且满足最小冷却间隔）时触发滚动重搜。"""
        if not hasattr(base_env, "save_state"):
            return False
        t_now = float(base_env.engine.state.t_now)
        cur_rework = int(getattr(base_env.engine, "total_rework_count", 0))
        if cur_rework > self._last_rework_count:
            self._last_rework_count = cur_rework
            return True
        if (t_now - self._last_reopt_t) >= self.min_reopt_interval_h and hasattr(
            base_env.engine, "get_pc_window_slack_norm"
        ):
            if float(base_env.engine.get_pc_window_slack_norm()) < self.slack_trigger_threshold:
                return True
        return False

    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = True,
        **kwargs: Any,
    ) -> int:
        """若触发重调度事件则在限时内克隆重搜，随后用最新基因解码动作。"""
        base_env = getattr(self._env_ref, "unwrapped", self._env_ref)
        if base_env is not None and self._should_reoptimize(base_env):
            t0 = time.perf_counter()
            snap = base_env.save_state()
            new_g, _, _ = _search_genome_time_limited(
                eval_fn=lambda g: _eval_genome_from_snapshot(
                    base_env, snap, g, self.n_items, self.k_window
                ),
                init_genome=self.current_genome,
                mode=self.mode,
                time_limit_s=self.reopt_time_limit_s,
                seed=self.seed + self.reopt_count * 31,
            )
            dt_s = time.perf_counter() - t0
            self.current_genome = new_g
            self._decoder = MetaHeuristicPolicy(new_g, self.n_items, self.k_window)
            self._decoder.bind_env(self._env_ref)
            self._last_reopt_t = float(base_env.engine.state.t_now)
            self.reopt_count += 1
            self.total_reopt_time_s += dt_s
            self.max_single_reopt_s = max(self.max_single_reopt_s, dt_s)

        return self._decoder.select_action(agent_id, obs, mask, deterministic=deterministic)


def _solve_oracle_worker(args_tuple: Tuple[Any, ...]) -> Dict[str, Any]:
    """独立子进程：在固定 mc_seed 的已知扰动轨迹上执行事后全知离线搜索。"""
    scenario, env_cfg, perturbation, mc_seed, mode, time_limit_s = args_tuple
    t0 = time.perf_counter()
    env = make_omw_env(scenario=scenario, cfg=env_cfg, perturbation=perturbation)
    n_items = scenario.n_items
    k_win = int(env_cfg.k_window)

    def _eval_fixed_mc(genome: np.ndarray) -> float:
        pol = MetaHeuristicPolicy(genome=genome, n_items=n_items, k_window=k_win)
        pol.bind_env(env)
        ag, obs, mask, _ = env.reset(seed=int(mc_seed), progress=1.0)
        while ag is not None:
            act = pol.select_action(ag, obs, mask, deterministic=True)
            ag, _, _ = env.step(ag, act)
            if ag is not None:
                obs, mask = env.current_obs, env.current_mask
        return float(env.engine.total_cost)

    init_g = np.full(n_items + NUM_THRESH_GENES, 0.5, dtype=np.float64)
    best_g, best_tpc, n_evals = _search_genome_time_limited(
        eval_fn=_eval_fixed_mc,
        init_genome=init_g,
        mode=mode,
        time_limit_s=float(time_limit_s),
        seed=int(mc_seed) * 13 + 7,
    )
    return {
        "mc_seed": int(mc_seed),
        "oracle_tpc": float(best_tpc),
        "n_evals": int(n_evals),
        "search_time_s": float(time.perf_counter() - t0),
        "best_genome": best_g.tolist(),
    }


class HindsightOracleSolver:
    """事后全知离线最优（Hindsight Oracle）：支持多进程并行求解 CRN 样本上界以核算 Regret。"""

    def __init__(
        self,
        scenario: ScenarioConfig,
        env_cfg: EnvConfig,
        perturbation: Optional[PerturbationConfig] = None,
        mode: str = "ga",
        time_limit_s: float = 15.0,
    ) -> None:
        self.scenario = scenario
        self.env_cfg = env_cfg
        self.perturbation = perturbation
        self.mode = mode
        self.time_limit_s = float(time_limit_s)

    def solve_episode(self, mc_seed: int) -> Dict[str, Any]:
        """单进程求解单个 mc_seed 的事后全知解。"""
        return _solve_oracle_worker(
            (self.scenario, self.env_cfg, self.perturbation, mc_seed, self.mode, self.time_limit_s)
        )

    def solve_batch_parallel(
        self, mc_seeds: Sequence[int], n_workers: int = 4
    ) -> List[Dict[str, Any]]:
        """多进程并行求解一批 CRN 样本的事后全知解。"""
        tasks = [
            (self.scenario, self.env_cfg, self.perturbation, int(s), self.mode, self.time_limit_s)
            for s in mc_seeds
        ]
        if n_workers <= 1 or len(tasks) <= 1:
            return [_solve_oracle_worker(t) for t in tasks]

        results: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
            futs = [pool.submit(_solve_oracle_worker, t) for t in tasks]
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda r: r["mc_seed"])
        return results
