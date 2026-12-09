"""mini_6.json 极小确定性算例上的 Memetic GA 与 ALNS 自动化自证单测（输出隔离至 _smoke_tmp）。"""

from pathlib import Path
import numpy as np

from agents.alns_solver import ALNSSolver
from agents.base_metaheuristic import (
    load_genome,
    save_convergence_csv,
    save_genome,
)
from agents.heuristic_agent import HeuristicAgent
from agents.memetic_ga import MemeticGASolver
from agents.rule_baselines import screen_rule_combinations
from config.env_config import EnvConfig, PROJECT_ROOT
from config.scenario_schema import load_scenario_json
from env_wrappers.omw_aec_env import OMWAECEnv


SCENARIO_MINI_6 = PROJECT_ROOT / "configs" / "scenarios" / "mini_6.json"
SMOKE_TMP_DIR = PROJECT_ROOT / "results" / "_smoke_tmp" / "meta_mini6"


def _eval_heuristic_mini6() -> float:
    """在 mini_6.json 确定性物理口径下评估默认 HeuristicAgent 的 TPC。"""
    sc = load_scenario_json(SCENARIO_MINI_6)
    cfg = EnvConfig(
        alpha_init=0.0,
        enable_mask_annealing=False,
        soft_mask_anneal_end=0.0,
        enable_invariants=True,
    )
    env = OMWAECEnv(scenario=sc, cfg=cfg, obs_mode="mode_b")
    agent = HeuristicAgent(k_window=env.cfg.k_window)
    ag, obs, mask, info = env.reset_async(seed=0, progress=1.0)
    while ag is not None:
        assert obs is not None and mask is not None
        act = agent.select_action(ag, obs, mask, deterministic=True)
        ag, _, info = env.step_async(ag, act)
        obs = info["next_obs"]
        mask = info["next_mask"]
    assert info["terminated"] and not info["is_max_time_fail"], "Heuristic 在 mini_6 未完工"
    return float(info["total_cost"])


def _assert_tail_converged(history: list[dict], algo_label: str) -> None:
    """验证收敛曲线单调不增且末段 20% 迭代趋稳（波动幅度 <= 2%）。"""
    assert len(history) >= 2, f"{algo_label} 收敛历史过短: {len(history)}"
    tpcs = [float(h["best_tpc"]) for h in history]
    for i in range(1, len(tpcs)):
        assert tpcs[i] <= tpcs[i - 1] + 1e-6, (
            f"{algo_label} best_tpc 出现非单调反弹: iter {i-1} ({tpcs[i-1]}) -> {i} ({tpcs[i]})"
        )
    tail_len = max(2, int(round(len(tpcs) * 0.20)))
    tail = tpcs[-tail_len:]
    rel_spread = (max(tail) - min(tail)) / max(abs(min(tail)), 1.0)
    assert rel_spread <= 0.02, (
        f"{algo_label} 末段 20% 尚未趋稳: tail={tail}, rel_spread={rel_spread:.4f}"
    )


def test_memetic_ga_and_alns_on_mini_6() -> None:
    """验证 Memetic GA 与 ALNS 在 mini_6 上 100% 完工、不劣于 Heuristic、末段收敛且文件读写无误。"""
    sc = load_scenario_json(SCENARIO_MINI_6)
    heur_tpc = _eval_heuristic_mini6()
    best_rule, recs = screen_rule_combinations(
        sc, out_csv=SMOKE_TMP_DIR / "mini6_rule_grid.csv"
    )
    best_rule_tpc = float(recs[0]["tpc"])

    ga = MemeticGASolver(
        pop_size=20,
        max_iters=45,
        time_limit_s=25.0,
        local_search_steps=6,
        n_workers=1,
    )
    ga_res = ga.solve(sc, seed=0)

    alns = ALNSSolver(
        max_iters=80,
        time_limit_s=25.0,
        n_workers=1,
    )
    alns_res = alns.solve(sc, seed=0)

    for label, res in (("Memetic GA", ga_res), ("ALNS", alns_res)):
        assert res.completion_rate == 1.0, f"{label} 未 100% 完工: {res.completion_rate}"
        assert res.best_genome.shape == (sc.n_items + 8,)
        assert np.all((res.best_genome >= 0.0) & (res.best_genome <= 1.0))
        assert res.best_tpc <= heur_tpc + 1e-6, (
            f"{label} TPC ({res.best_tpc:.2f}) 劣于 Heuristic ({heur_tpc:.2f})"
        )
        _assert_tail_converged(res.convergence_history, label)

    # 验证解向量与收敛曲线隔离落盘和重加载（严禁触碰 results/benchmark_*.csv）
    g_path = save_genome(ga_res.best_genome, SMOKE_TMP_DIR / "ga_best_genome.npy")
    loaded = load_genome(g_path)
    assert np.allclose(loaded, ga_res.best_genome)
    csv_path = save_convergence_csv(
        alns_res.convergence_history, SMOKE_TMP_DIR / "alns_convergence.csv"
    )
    assert csv_path.exists() and csv_path.stat().st_size > 0

    print(
        f"[test_memetic_ga_and_alns_on_mini_6] passed:\n"
        f"  Heuristic TPC={heur_tpc:.2f} | Best-Rule ({best_rule.rule_name}) TPC={best_rule_tpc:.2f}\n"
        f"  Memetic GA TPC={ga_res.best_tpc:.2f} (search={ga_res.search_time_s:.2f}s, iters={ga_res.metadata['generations']})\n"
        f"  ALNS       TPC={alns_res.best_tpc:.2f} (search={alns_res.search_time_s:.2f}s, iters={alns_res.metadata['iterations']})"
    )


def test_dual_stopping_conditions() -> None:
    """验证迭代上限与时间上限双停止条件均精准生效。"""
    sc = load_scenario_json(SCENARIO_MINI_6)

    # 1. 迭代上限生效验证
    ga_iter = MemeticGASolver(pop_size=8, max_iters=3, time_limit_s=60.0, local_search_steps=1)
    r_ga_iter = ga_iter.solve(sc, seed=1)
    assert r_ga_iter.metadata["generations"] == 3
    assert r_ga_iter.metadata["stop_reason"] == "max_iters"

    alns_iter = ALNSSolver(max_iters=5, time_limit_s=60.0)
    r_alns_iter = alns_iter.solve(sc, seed=1)
    assert r_alns_iter.metadata["iterations"] == 5
    assert r_alns_iter.metadata["stop_reason"] == "max_iters"

    # 2. 时间上限生效验证（设置 0.15s 限时配合 10000 轮上限，验证提前安全停止）
    ga_time = MemeticGASolver(pop_size=12, max_iters=10000, time_limit_s=0.15, local_search_steps=2)
    r_ga_time = ga_time.solve(sc, seed=2)
    assert r_ga_time.metadata["generations"] < 10000
    assert r_ga_time.metadata["stop_reason"] == "time_limit"

    alns_time = ALNSSolver(max_iters=10000, time_limit_s=0.15)
    r_alns_time = alns_time.solve(sc, seed=2)
    assert r_alns_time.metadata["iterations"] < 10000
    assert r_alns_time.metadata["stop_reason"] == "time_limit"

    print("[test_dual_stopping_conditions] passed.")


if __name__ == "__main__":
    test_memetic_ga_and_alns_on_mini_6()
    test_dual_stopping_conditions()
