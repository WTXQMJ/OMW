"""随机扰动与防泄露韧性压测单测：验证 det 位级等价、重度扰动 100 局零死锁、5 大守恒与 7 项账本守恒。"""

import numpy as np

from config.env_config import EnvConfig, PROJECT_ROOT
from config.perturbation_schema import load_perturbation_json
from config.scenario_schema import apply_scenario_cost_rates, load_scenario_json
from env.omw_env import OMWEnv
from env_wrappers.omw_aec_env import OMWAECEnv
from env_wrappers.stochastic_engine import StochasticOMWEnv, make_omw_env
from utils.runtime_guard import assert_post_eval_gate


def test_det_passthrough_bit_equivalence() -> None:
    """断言 det.json 直接透传原冻结 OMWEnv，与原版行为 100% 位级等价。"""
    sc = load_scenario_json(PROJECT_ROOT / "configs" / "scenarios" / "base_26.json")
    det_cfg = load_perturbation_json(
        PROJECT_ROOT / "configs" / "perturbations" / "det.json"
    )
    env_cfg = apply_scenario_cost_rates(EnvConfig(), sc)

    env_det = make_omw_env(scenario=sc, cfg=env_cfg, perturbation=det_cfg)
    assert type(env_det) is OMWEnv, f"det.json 未透传原版 OMWEnv: {type(env_det)}"

    env_ref = OMWEnv(scenario=sc, cfg=env_cfg)
    rng1 = np.random.default_rng(77)
    rng2 = np.random.default_rng(77)

    ag1, obs1, mask1, info1 = env_det.reset(seed=77, progress=1.0)
    ag2, obs2, mask2, info2 = env_ref.reset(seed=77, progress=1.0)
    while ag1 is not None:
        assert ag1 == ag2
        assert np.array_equal(obs1, obs2)
        assert np.array_equal(mask1, mask2)
        a1 = int(rng1.choice(np.flatnonzero(mask1 > 0)))
        a2 = int(rng2.choice(np.flatnonzero(mask2 > 0)))
        assert a1 == a2
        ag1, _, info1 = env_det.step(ag1, a1)
        ag2, _, info2 = env_ref.step(ag2, a2)
        if ag1 is not None:
            obs1, mask1 = info1["next_obs"], info1["next_mask"]
            obs2, mask2 = info2["next_obs"], info2["next_mask"]

    assert abs(float(info1["total_cost"]) - float(info2["total_cost"])) < 1e-9
    print("[PASS] det.json 100% bit-equivalent passthrough to frozen OMWEnv")


def test_transit_obs_ext_dimensions_and_non_leakage() -> None:
    """验证开启 enable_transit_obs_ext=True 后维度精确为 PA=27/TA=11/AA=9/Critic=29(32) 且无未来剧透。"""
    sc = load_scenario_json(PROJECT_ROOT / "configs" / "scenarios" / "base_26.json")
    sev = load_perturbation_json(
        PROJECT_ROOT / "configs" / "perturbations" / "full_stochastic_severe.json"
    )
    env_cfg = apply_scenario_cost_rates(EnvConfig(), sc)

    raw_env = make_omw_env(
        scenario=sc, cfg=env_cfg, perturbation=sev, enable_transit_obs_ext=True
    )
    assert isinstance(raw_env, StochasticOMWEnv)
    aec = OMWAECEnv(base_env=raw_env, obs_mode="mode_b")
    spec = aec.obs_spec
    assert spec["pa_obs_dim"] == 27
    assert spec["ta_obs_dim"] == 11, f"TA 扩展维度错误: {spec['ta_obs_dim']}"
    assert spec["aa_obs_dim"] == 9, f"AA 扩展维度错误: {spec['aa_obs_dim']}"
    assert spec["global_state_dim"] == 29, f"Critic 扩展维度错误: {spec['global_state_dim']}"
    assert spec["global_state_onehot_dim"] == 32

    ag, obs, mask, info = aec.reset_async(seed=100, progress=1.0)
    rng = np.random.default_rng(100)
    checked_pa_ext_dt = False
    while ag is not None:
        assert obs is not None and mask is not None
        assert np.all(np.isfinite(obs)), f"观测出现 NaN/Inf: agent={ag}"
        assert float(np.min(obs)) >= -1.0 - 1e-6 and float(np.max(obs)) <= 1.0 + 1e-6
        if ag == "PA":
            # Mode B 随机外单开启时 next_ext_window_dt (index 5) 必须恒置 1.0 防剧透
            assert abs(float(obs[5]) - 1.0) < 1e-6, (
                f"Mode B 随机外单泄露未来窗口: obs[5]={obs[5]}"
            )
            checked_pa_ext_dt = True
        g29 = aec.global_state(append_agent_id=False)
        g32 = aec.global_state(append_agent_id=True)
        assert g29.shape == (29,) and g32.shape == (32,)
        assert np.all(np.isfinite(g32))

        act = int(rng.choice(np.flatnonzero(mask > 0)))
        ag, _, info = aec.step_async(ag, act)
        if ag is not None:
            obs, mask = info["next_obs"], info["next_mask"]

    assert checked_pa_ext_dt
    assert_post_eval_gate(aec, info)
    print(
        "[PASS] Transit ext dims (TA=11, AA=9, Critic=29/32) & Mode B non-leakage verified"
    )


def _stress_test_scenario(scenario_filename: str, n_episodes: int = 100) -> None:
    """在指定算例与重度随机扰动下执行 100 局随机合法策略压测，校验零死锁与守恒。"""
    sc = load_scenario_json(PROJECT_ROOT / "configs" / "scenarios" / scenario_filename)
    sev = load_perturbation_json(
        PROJECT_ROOT / "configs" / "perturbations" / "full_stochastic_severe.json"
    )
    env_cfg = apply_scenario_cost_rates(
        EnvConfig(enable_invariants=True, enable_mask_annealing=False, alpha_init=0.0),
        sc,
    )

    raw_env = make_omw_env(
        scenario=sc, cfg=env_cfg, perturbation=sev, enable_transit_obs_ext=True
    )
    aec = OMWAECEnv(base_env=raw_env, obs_mode="mode_b")

    total_reworks = 0
    stage_totals = {"PA": 0, "TA": 0, "AA": 0}
    completed_cnt = 0

    for ep in range(n_episodes):
        rng = np.random.default_rng(1000 + ep)
        ag, obs, mask, info = aec.reset_async(seed=1000 + ep, progress=1.0)
        while ag is not None:
            assert obs is not None and mask is not None
            assert np.all(np.isfinite(obs))
            legal = np.flatnonzero(mask > 0)
            assert len(legal) >= 1, f"ep={ep} agent={ag} 无合法动作"
            act = int(rng.choice(legal))
            ag, _, info = aec.step_async(ag, act)
            if ag is not None:
                obs, mask = info["next_obs"], info["next_mask"]

        assert_post_eval_gate(aec, info)
        aec.engine.state.check_invariants()
        total_reworks += int(info.get("rework_count", 0))
        by_stage = info.get("qc_rework_by_stage", {})
        for k in stage_totals:
            stage_totals[k] += int(by_stage.get(k, 0))
        if bool(info["terminated"]) and not bool(info["is_max_time_fail"]):
            completed_cnt += 1

    assert total_reworks > 0, f"{scenario_filename} 100 局压测未触发任何报废回拨"
    print(
        f"[PASS] {sc.name} (N={sc.n_items}) x {n_episodes} severe stochastic eps: "
        f"deadlock=0%, total_reworks={total_reworks} {stage_totals}, "
        f"random_policy_completed={completed_cnt}/{n_episodes}"
    )


def main() -> None:
    test_det_passthrough_bit_equivalence()
    test_transit_obs_ext_dimensions_and_non_leakage()
    _stress_test_scenario("base_26.json", n_episodes=100)
    _stress_test_scenario("scale_60.json", n_episodes=100)
    print("[test_stochastic_resilience] ALL PASSED")


if __name__ == "__main__":
    main()
