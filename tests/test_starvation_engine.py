"""S 曲线断供归责引擎单测：校验守恒、基准零窝工、越界防护、随机报废单调性与 obs_spec 对齐。"""

from pathlib import Path
import numpy as np

from agents.heuristic_agent import HeuristicAgent
from config.env_config import EnvConfig, PROJECT_ROOT
from config.perturbation_schema import load_perturbation_json
from config.scenario_schema import load_scenario_json
from env.state_arrays import STATUS_DONE
from env_wrappers.omw_aec_env import OMWAECEnv
from env_wrappers.stochastic_engine import make_omw_env


BASE_26_PATH = PROJECT_ROOT / "configs" / "scenarios" / "base_26.json"
SEVERE_PERT_PATH = PROJECT_ROOT / "configs" / "perturbations" / "full_stochastic_severe.json"


def _run_episode(env, policy, seed: int = 0):
    """运行单局确定性策略并返回终局 info 与累计奖励。"""
    policy.reset_episode()
    ag, obs, mask, info = env.reset(seed=seed, progress=1.0)
    total_rew = {"PA": 0.0, "TA": 0.0, "AA": 0.0}
    prev_done = 0
    while ag is not None:
        act = policy.select_action(ag, obs, mask, deterministic=True)
        ag, transitions, info = env.step(ag, act)
        for t_ag, tr in transitions.items():
            total_rew[t_ag] += float(tr[0])
        cur_done = int(np.sum(env.engine.state.status == STATUS_DONE))
        assert cur_done >= prev_done, f"n_done decreased: {prev_done} -> {cur_done}"
        prev_done = cur_done
        if ag is not None:
            obs = env.current_obs
            mask = env.current_mask
    return info, total_rew


def test_heuristic_zero_starvation_and_conservation() -> None:
    """校验确定性 Heuristic 自身窝工严格为 0，且 alpha=0 时 7 项账本守恒误差 < 1e-6。"""
    scenario = load_scenario_json(BASE_26_PATH)
    cfg = EnvConfig(
        crane_billing_mode="s_curve",
        c_starve=350.0,
        starve_buf_h=0.0,
        alpha_init=0.0,
        enable_mask_annealing=False,
        enable_invariants=True,
    )
    env = make_omw_env(scenario=scenario, cfg=cfg)
    policy = HeuristicAgent(k_window=cfg.k_window)
    info, total_rew = _run_episode(env, policy, seed=0)

    bd = info["cost_breakdown"]
    assert abs(float(bd["crane_idle"])) < 1e-6, (
        f"Heuristic baseline should have ~0 starvation under buf=0, got {bd['crane_idle']}"
    )
    sum_bd = sum(float(v) for v in bd.values()) + float(info["trunc_fail_penalty"])
    assert abs(sum_bd - float(info["total_cost"])) < 1e-6, (
        f"Cost breakdown mismatch: {sum_bd} vs {info['total_cost']}"
    )
    for ag, r_sum in total_rew.items():
        restored = -r_sum * float(cfg.reference_core_cost)
        assert abs(restored - float(info["total_cost"])) < 1e-4, (
            f"Agent {ag} reward conservation failed: {restored} vs {info['total_cost']}"
        )
    # 校验终局 n_done >= N 越界防护
    assert env.engine.get_current_starve_trigger() is None
    assert env.engine.get_pc_window_slack_norm() == 1.0
    assert env.engine.integrate_continuous_cost(1000.0, 1010.0) == 0.0
    print("[PASS] test_heuristic_zero_starvation_and_conservation")


def test_stochastic_starvation_monotonic() -> None:
    """校验叠加 full_stochastic_severe 质检报废后 n_done 单调不减且触发真实断供窝工。"""
    scenario = load_scenario_json(BASE_26_PATH)
    pert = load_perturbation_json(SEVERE_PERT_PATH)
    cfg = EnvConfig(
        crane_billing_mode="s_curve",
        c_starve=350.0,
        starve_buf_h=4.0,
        alpha_init=0.0,
        enable_mask_annealing=False,
        enable_invariants=True,
    )
    env = make_omw_env(scenario=scenario, cfg=cfg, perturbation=pert)
    policy = HeuristicAgent(k_window=cfg.k_window)
    starve_vals = []
    for s in range(5):
        info, _ = _run_episode(env, policy, seed=1000 + s)
        bd = info["cost_breakdown"]
        starve_vals.append(float(bd["crane_idle"]))
        assert abs(sum(float(v) for v in bd.values()) + float(info["trunc_fail_penalty"]) - float(info["total_cost"])) < 1e-6
    assert any(v > 0.0 for v in starve_vals), f"Expected positive starvation under severe perturbation, got {starve_vals}"
    print(f"[PASS] test_stochastic_starvation_monotonic | starve={starve_vals}")


def test_aec_obs_spec_modes() -> None:
    """校验 OMWAECEnv 在 s_curve 下 mode_b 与 mode_a 的动态 obs_spec 与观测值域 [-1, 1]。"""
    scenario = load_scenario_json(BASE_26_PATH)
    cfg = EnvConfig(crane_billing_mode="s_curve", c_starve=350.0, starve_buf_h=4.0)

    for mode in ("mode_b", "mode_a"):
        raw = make_omw_env(scenario=scenario, cfg=cfg)
        aec = OMWAECEnv(base_env=raw, obs_mode=mode)
        spec = aec.obs_spec
        assert spec["base_pa_ctx_dim"] == 8, f"Expected base_pa_ctx_dim=8, got {spec['base_pa_ctx_dim']}"
        assert spec["global_state_dim"] == 26, f"Expected global_state_dim=26, got {spec['global_state_dim']}"
        ag, obs, mask, _ = aec.reset_async(seed=0, progress=1.0)
        assert obs.shape == (spec["obs_dims"][ag],), f"Shape mismatch in {mode}: {obs.shape} vs {spec['obs_dims'][ag]}"
        assert np.all(np.isfinite(obs)) and np.all((obs >= -1.0001) & (obs <= 1.0001))
    print("[PASS] test_aec_obs_spec_modes")


def test_scale_ref_cost_conservation() -> None:
    """校验 scale_60 下 scale_ref_cost=True 时 c_ref(N) 动态缩放与 alpha=0 账本守恒。"""
    scale_60_path = PROJECT_ROOT / "configs" / "scenarios" / "scale_60.json"
    scenario = load_scenario_json(scale_60_path)
    cfg = EnvConfig(
        crane_billing_mode="s_curve",
        c_starve=350.0,
        starve_buf_h=4.0,
        scale_ref_cost=True,
        alpha_init=0.0,
        enable_mask_annealing=False,
        enable_invariants=True,
    )
    env = make_omw_env(scenario=scenario, cfg=cfg)
    expected_c_ref = 10000.0 * (float(scenario.n_items) / 26.0)
    assert abs(float(env.cfg.reference_core_cost) - expected_c_ref) < 1e-6

    policy = HeuristicAgent(k_window=cfg.k_window)
    info, total_rew = _run_episode(env, policy, seed=0)
    c_ref_used = float(info["reference_core_cost"])
    assert abs(c_ref_used - expected_c_ref) < 1e-6
    for ag, r_sum in total_rew.items():
        restored = -r_sum * c_ref_used
        assert abs(restored - float(info["total_cost"])) < 1e-3, (
            f"Scale-60 agent {ag} conservation failed: {restored} vs {info['total_cost']}"
        )
    print(f"[PASS] test_scale_ref_cost_conservation | N={scenario.n_items}, c_ref={c_ref_used:.1f}")


def test_slot_dag_ext_and_attention_actor() -> None:
    """校验 PA 7 维 DAG 槽位扩展与 PASlotAttentionActor 动态前向/掩码。"""
    import torch
    from config.train_config import TrainConfig
    from models import build_actors

    scenario = load_scenario_json(BASE_26_PATH)
    cfg = EnvConfig(
        crane_billing_mode="s_curve",
        enable_slot_dag_ext=True,
    )
    raw = make_omw_env(scenario=scenario, cfg=cfg)
    aec = OMWAECEnv(base_env=raw, obs_mode="mode_b")
    spec = aec.obs_spec
    assert spec["pa_slot_dim"] == 7, f"Expected pa_slot_dim=7, got {spec['pa_slot_dim']}"
    assert spec["pa_obs_dim"] == 8 + 5 * 7

    train_cfg = TrainConfig(actor_arch="slot_attention")
    actors = build_actors(train_cfg, cfg, obs_spec=spec)
    ag, obs, mask, _ = aec.reset_async(seed=0, progress=1.0)
    logits = actors[ag](
        torch.as_tensor(obs, dtype=torch.float32),
        torch.as_tensor(mask, dtype=torch.int8),
    )
    assert logits.shape == (spec["act_dims"][ag],)
    assert torch.all(torch.isfinite(logits))
    print("[PASS] test_slot_dag_ext_and_attention_actor")


def test_snapshot_clone_isolation() -> None:
    """校验 save_state / clone_from_snapshot 克隆推演零污染主环境，且同种子完全可复现。"""
    scenario = load_scenario_json(BASE_26_PATH)
    pert = load_perturbation_json(SEVERE_PERT_PATH)
    cfg = EnvConfig(crane_billing_mode="s_curve", c_starve=350.0, starve_buf_h=4.0)
    env = make_omw_env(scenario=scenario, cfg=cfg, perturbation=pert)
    policy = HeuristicAgent(k_window=cfg.k_window)

    ag, obs, mask, _ = env.reset(seed=42, progress=1.0)
    for _ in range(15):
        if ag is None:
            break
        act = policy.select_action(ag, obs, mask, deterministic=True)
        ag, _, _ = env.step(ag, act)
        if ag is not None:
            obs, mask = env.current_obs, env.current_mask

    # 记录主环境在快照时刻的关键状态
    snap = env.save_state()
    t_before = float(env.engine.state.t_now)
    cost_before = float(env.engine.total_cost)
    status_before = env.engine.state.status.copy()
    fel_len_before = len(env.engine.fel)

    def _rollout_clone(clone_seed: int, force_det: bool) -> float:
        c_env = env.clone_from_snapshot(snap, seed=clone_seed, force_deterministic=force_det)
        c_ag = c_env.current_agent
        c_obs = c_env.current_obs
        c_mask = c_env.current_mask
        while c_ag is not None:
            c_act = policy.select_action(c_ag, c_obs, c_mask, deterministic=True)
            c_ag, _, _ = c_env.step(c_ag, c_act)
            if c_ag is not None:
                c_obs, c_mask = c_env.current_obs, c_env.current_mask
        return float(c_env.engine.total_cost)

    c1 = _rollout_clone(101, force_det=False)
    c2 = _rollout_clone(101, force_det=False)
    _ = _rollout_clone(202, force_det=True)

    # 断言同种子可复现，且主环境 100% 未被污染
    assert abs(c1 - c2) < 1e-6, f"Clone reproducibility failed: {c1} vs {c2}"
    assert float(env.engine.state.t_now) == t_before
    assert float(env.engine.total_cost) == cost_before
    assert np.array_equal(env.engine.state.status, status_before)
    assert len(env.engine.fel) == fel_len_before
    print(f"[PASS] test_snapshot_clone_isolation | clone_tpc={c1:.1f}")


def test_rolling_meta_and_oracle_smoke() -> None:
    """冒烟校验限时 RollingMetaPolicy 事件触发重搜与 HindsightOracleSolver。"""
    from agents.rolling_meta import HindsightOracleSolver, RollingMetaPolicy

    scenario = load_scenario_json(BASE_26_PATH)
    pert = load_perturbation_json(SEVERE_PERT_PATH)
    cfg = EnvConfig(crane_billing_mode="s_curve", c_starve=350.0, starve_buf_h=4.0)
    env = make_omw_env(scenario=scenario, cfg=cfg, perturbation=pert)

    policy = RollingMetaPolicy(
        n_items=scenario.n_items,
        k_window=cfg.k_window,
        mode="ga",
        reopt_time_limit_s=0.15,
        seed=0,
    )
    policy.bind_env(env)
    info, _ = _run_episode(env, policy, seed=1001)
    assert info["total_cost"] > 0.0
    assert policy.reopt_count >= 0

    oracle = HindsightOracleSolver(
        scenario=scenario, env_cfg=cfg, perturbation=pert, mode="ga", time_limit_s=0.2
    )
    res = oracle.solve_episode(mc_seed=1001)
    assert res["oracle_tpc"] > 0.0 and res["n_evals"] >= 1
    print(
        f"[PASS] test_rolling_meta_and_oracle_smoke | reopt={policy.reopt_count}, "
        f"rolling_tpc={info['total_cost']:.1f}, oracle_tpc={res['oracle_tpc']:.1f}"
    )


def test_rolling_window_planner_smoke() -> None:
    """冒烟校验 RollingTimeWindowPlanner 输出 P50/P90 塔吊预约窗且零污染主环境。"""
    from planner.rolling_window_planner import RollingTimeWindowPlanner

    scenario = load_scenario_json(BASE_26_PATH)
    pert = load_perturbation_json(SEVERE_PERT_PATH)
    cfg = EnvConfig(crane_billing_mode="s_curve", c_starve=350.0, starve_buf_h=4.0)
    env = make_omw_env(scenario=scenario, cfg=cfg, perturbation=pert)
    policy = HeuristicAgent(k_window=cfg.k_window)
    env.reset(seed=0, progress=1.0)

    planner = RollingTimeWindowPlanner(n_mc=5, seed_start=6000)
    plan = planner.plan_from_env(env, policy)
    assert len(plan["crane_booking_windows"]) >= 1
    for w in plan["crane_booking_windows"]:
        assert w["p50_start_h"] <= w["p50_end_h"]
        assert w["p90_start_h"] <= w["p90_end_h"]
    print(
        f"[PASS] test_rolling_window_planner_smoke | bookings={len(plan['crane_booking_windows'])}, "
        f"time={plan['planning_time_ms']:.1f}ms"
    )


if __name__ == "__main__":
    test_heuristic_zero_starvation_and_conservation()
    test_stochastic_starvation_monotonic()
    test_aec_obs_spec_modes()
    test_scale_ref_cost_conservation()
    test_slot_dag_ext_and_attention_actor()
    test_snapshot_clone_isolation()
    test_rolling_meta_and_oracle_smoke()
    test_rolling_window_planner_smoke()
    print("[ALL PASS] test_starvation_engine")
