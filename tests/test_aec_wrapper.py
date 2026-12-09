"""OMWAECEnv 与 JointActionCacheWrapper 的接口、终局掩码、Mode A 中间插入与多规模切换单测。"""

import numpy as np
import torch

from config.env_config import EnvConfig, PROJECT_ROOT
from config.scenario_schema import apply_scenario_cost_rates, load_scenario_json
from env.omw_env import OMWEnv
from env_wrappers import JointActionCacheWrapper, OMWAECEnv
from models.pa_network import PASharedScorerActor


SCENARIOS_DIR = PROJECT_ROOT / "configs" / "scenarios"


def _sample_legal(rng: np.random.Generator, mask: np.ndarray) -> int:
    """从合法动作掩码中均匀随机采样一个动作。"""
    legal = np.flatnonzero(mask == 1)
    assert len(legal) >= 1, f"检测到全 0 非法动作掩码: {mask}"
    return int(rng.choice(legal))


def test_mode_b_vs_mode_a_middle_insertion() -> None:
    """验证动态 obs_spec 与 mode_a 在 PA context 与 slots 中间插入 s_global 且零错位。"""
    sc = load_scenario_json(SCENARIOS_DIR / "base_26.json")
    env_b = OMWAECEnv(scenario=sc, obs_mode="mode_b")
    env_a = OMWAECEnv(scenario=sc, obs_mode="mode_a")

    assert env_b.obs_spec["pa_ctx_dim"] == 7
    assert env_b.obs_spec["pa_slot_dim"] == 4
    assert env_b.obs_spec["pa_obs_dim"] == 27
    assert env_b.obs_spec["ta_obs_dim"] == 8
    assert env_b.obs_spec["aa_obs_dim"] == 8
    assert env_b.obs_spec["global_state_dim"] == 25

    assert env_a.obs_spec["pa_ctx_dim"] == 32
    assert env_a.obs_spec["pa_slot_dim"] == 4
    assert env_a.obs_spec["pa_obs_dim"] == 52
    assert env_a.obs_spec["ta_obs_dim"] == 33
    assert env_a.obs_spec["aa_obs_dim"] == 33

    ag_b, obs_b, mask_b, info_b = env_b.reset_async(seed=123, progress=0.5)
    ag_a, obs_a, mask_a, info_a = env_a.reset_async(seed=123, progress=0.5)
    assert ag_b == ag_a == "PA"
    assert obs_b is not None and obs_a is not None
    assert np.array_equal(mask_b, mask_a)

    s_global = info_b["global_state"]
    assert np.allclose(s_global, info_a["global_state"])
    assert np.allclose(obs_a[:7], obs_b[:7]), "PA 原生 7 维上下文在 mode_a 中发生偏移"
    assert np.allclose(obs_a[7:32], s_global), "PA 中间插入的 25 维 s_global 不匹配"
    assert np.allclose(obs_a[32:], obs_b[7:]), "PA 末尾 K*4 槽位特征在 mode_a 中发生错位"

    # 验证 TA 与 AA 的 mode_a 拼接边界
    for sub_ag in ("TA", "AA"):
        sub_b = env_b.observe(sub_ag)["observation"]
        sub_a = env_a.observe(sub_ag)["observation"]
        assert np.allclose(sub_a[:8], sub_b)
        assert np.allclose(sub_a[8:], s_global)

    # 验证 PASharedScorerActor 动态读取 pa_ctx_dim=32 可直接前向推理零报错
    pa_net = PASharedScorerActor(
        k_window=env_a.obs_spec["k_window"],
        context_dim=env_a.obs_spec["pa_ctx_dim"],
        slot_dim=env_a.obs_spec["pa_slot_dim"],
    )
    logits = pa_net(
        torch.as_tensor(obs_a, dtype=torch.float32),
        torch.as_tensor(mask_a, dtype=torch.int8),
    )
    assert logits.shape == (env_a.act_dims["PA"],)
    assert torch.isfinite(logits).all()
    print("[test_mode_b_vs_mode_a_middle_insertion] passed.")


def test_terminated_all_ones_vs_truncated_hard_mask() -> None:
    """验证 terminated 终局返回全 1 占位掩码，而 truncated 步数保险丝返回真实硬掩码。"""
    sc_mini = load_scenario_json(SCENARIOS_DIR / "mini_6.json")
    rng = np.random.default_rng(7)

    # 1. 正常完工 terminated=True -> 终局全 1 掩码
    env_done = OMWAECEnv(scenario=sc_mini, obs_mode="mode_b")
    ag, _, mask, _ = env_done.reset_async(seed=7, progress=1.0)
    last_trans = {}
    while ag is not None:
        assert mask is not None
        act = _sample_legal(rng, mask)
        ag, last_trans, info = env_done.step_async(ag, act)
        mask = info["next_mask"]

    assert info["terminated"] is True and info["truncated"] is False
    assert len(last_trans) >= 1
    for t_ag, (_, next_obs, next_mask, t_term, t_trunc) in last_trans.items():
        assert t_term is True and t_trunc is False
        assert next_obs.shape == (env_done.obs_dims[t_ag],)
        assert next_mask is not None and next_mask.shape == (env_done.act_dims[t_ag],)
        assert np.all(next_mask == 1), f"{t_ag} terminated 终局掩码未填全 1: {next_mask}"

    # 2. 超时失败 is_max_time_fail=True (terminated=True) -> 终局同样为全 1 掩码
    cfg_timeout = EnvConfig(max_time_multiplier=0.05)
    env_timeout = OMWAECEnv(
        scenario=sc_mini, cfg=cfg_timeout, obs_mode="mode_b", sync_scenario_cfg=True
    )
    ag, _, mask, _ = env_timeout.reset_async(seed=7, progress=1.0)
    while ag is not None:
        assert mask is not None
        act = _sample_legal(rng, mask)
        ag, last_trans, info = env_timeout.step_async(ag, act)
        mask = info["next_mask"]
    assert info["is_max_time_fail"] is True and info["terminated"] is True
    for t_ag, (_, _, next_mask, _, _) in last_trans.items():
        assert next_mask is not None and np.all(next_mask == 1)

    # 3. 步数保险丝截断 truncated=True, terminated=False -> 必须返回 s_final 的真实物理硬掩码
    sc_26 = load_scenario_json(SCENARIOS_DIR / "base_26.json")
    cfg_trunc_1 = EnvConfig(max_steps_min=1, max_steps_per_item=0)
    env_trunc_1 = OMWAECEnv(
        scenario=sc_26, cfg=cfg_trunc_1, obs_mode="mode_b", sync_scenario_cfg=True
    )
    ag, _, mask, _ = env_trunc_1.reset_async(seed=11, progress=1.0)
    assert ag == "PA" and mask is not None
    act = _sample_legal(rng, mask)
    ag_next, last_trans, info = env_trunc_1.step_async(ag, act)
    assert ag_next is None
    assert info["terminated"] is False and info["truncated"] is True
    # t_now=0 首步截断时厂内无成熟件、现场无车无货，TA 与 AA 真实硬掩码必为 [1,0,0] 与 [1,0,0,0]（绝非全 1）
    assert np.array_equal(
        env_trunc_1.observe("TA")["action_mask"], np.array([1, 0, 0], dtype=np.int8)
    )
    assert np.array_equal(
        env_trunc_1.observe("AA")["action_mask"], np.array([1, 0, 0, 0], dtype=np.int8)
    )

    cfg_trunc_5 = EnvConfig(max_steps_min=5, max_steps_per_item=0)
    env_trunc_5 = OMWAECEnv(
        scenario=sc_26, cfg=cfg_trunc_5, obs_mode="mode_b", sync_scenario_cfg=True
    )
    ag, _, mask, _ = env_trunc_5.reset_async(seed=11, progress=1.0)
    while ag is not None:
        assert mask is not None
        act = _sample_legal(rng, mask)
        ag, last_trans, info = env_trunc_5.step_async(ag, act)
        mask = info["next_mask"]
    assert info["terminated"] is False and info["truncated"] is True
    for t_ag, (_, _, next_mask, t_term, t_trunc) in last_trans.items():
        assert t_term is False and t_trunc is True
        assert next_mask is not None and int(np.sum(next_mask)) >= 1
        expected_hard = env_trunc_5._resolve_terminal_mask(t_ag, False, True)
        assert np.array_equal(next_mask, expected_hard)
    print("[test_terminated_all_ones_vs_truncated_hard_mask] passed.")


def test_multiscale_aec_iter_and_bit_equivalence() -> None:
    """验证 mini_6 / base_26 / scale_60 跨规模切换、标准 agent_iter 循环与账本位级等价。"""
    for sc_file in ("mini_6.json", "base_26.json", "scale_60.json"):
        sc = load_scenario_json(SCENARIOS_DIR / sc_file)
        base_cfg = apply_scenario_cost_rates(EnvConfig(alpha_init=0.0, enable_mask_annealing=False), sc)

        # 使用标准 PettingZoo agent_iter() 完整运行一局
        aec_env = OMWAECEnv(scenario=sc, cfg=base_cfg, obs_mode="mode_b", sync_scenario_cfg=False)
        aec_env.reset(seed=2026, options={"progress": 1.0})
        rng_aec = np.random.default_rng(99)

        cum_rew: dict[str, float] = {a: 0.0 for a in aec_env.possible_agents}
        acted_agents = set()
        final_info = {}

        for agent in aec_env.agent_iter():
            obs_dict, reward, termination, truncation, info = aec_env.last()
            assert obs_dict is not None
            obs_vec = obs_dict["observation"]
            act_mask = obs_dict["action_mask"]
            assert obs_vec.shape == (aec_env.obs_dims[agent],)
            assert act_mask.shape == (aec_env.act_dims[agent],)
            assert np.all(np.isfinite(obs_vec))
            assert np.all((obs_vec >= -1.0 - 1e-6) & (obs_vec <= 1.0 + 1e-6))

            cum_rew[agent] += reward
            final_info = info
            if termination or truncation:
                aec_env.step(None)
            else:
                acted_agents.add(agent)
                act = _sample_legal(rng_aec, act_mask)
                aec_env.step(act)

        assert aec_env.agents == [], "终局消费结束后 aec_env.agents 必须为空列表"

        # 对比冻结内核 OMWEnv 在相同随机动作流下的位级等价性与三方总账守恒
        raw_env = OMWEnv(scenario=sc, cfg=base_cfg)
        ag, _, raw_mask, raw_info = raw_env.reset(seed=2026, progress=1.0)
        rng_raw = np.random.default_rng(99)
        while ag is not None:
            assert raw_mask is not None
            act = _sample_legal(rng_raw, raw_mask)
            ag, _, raw_info = raw_env.step(ag, act)
            raw_mask = raw_info["next_mask"]

        assert abs(final_info["total_cost"] - raw_info["total_cost"]) == 0.0
        assert abs(final_info["t_now"] - raw_info["t_now"]) == 0.0
        for p_ag in acted_agents:
            reconstructed = -cum_rew[p_ag] * base_cfg.reference_core_cost
            assert abs(reconstructed - raw_info["total_cost"]) < 1e-5, (
                f"{sc_file} 智能体 {p_ag} AEC 累计奖励不守恒: {reconstructed} vs {raw_info['total_cost']}"
            )

    print("[test_multiscale_aec_iter_and_bit_equivalence] passed (mini_6, base_26, scale_60).")


def test_joint_action_cache_wrapper() -> None:
    """验证 JointActionCacheWrapper 首步全 0 初始化、动作 One-Hot 更新及深拷贝只读隔离。"""
    sc = load_scenario_json(SCENARIOS_DIR / "mini_6.json")
    env = JointActionCacheWrapper(OMWAECEnv(scenario=sc, obs_mode="mode_b"))
    rng = np.random.default_rng(1234)

    ag, obs, mask, info = env.reset_async(seed=42, progress=1.0)
    init_cache = info["joint_cache"]
    for p_ag in env.possible_agents:
        assert init_cache["has_acted"][p_ag] is False
        assert init_cache["last_actions_idx"][p_ag] == -1
        assert np.all(init_cache["last_actions_onehot"][p_ag] == 0.0)
        assert np.all(init_cache["last_obs"][p_ag] == 0.0)

    # 篡改返回快照不得污染 Wrapper 内部缓存
    init_cache["last_actions_onehot"]["PA"][0] = 999.0
    assert np.all(env.get_joint_cache()["last_actions_onehot"]["PA"] == 0.0)

    seen = set()
    while ag is not None:
        assert obs is not None and mask is not None
        prev_ag = ag
        prev_obs = obs.copy()
        act = _sample_legal(rng, mask)
        ag, _, info = env.step_async(prev_ag, act)

        pre_c = info["pre_joint_cache"]
        post_c = info["joint_cache"]
        if prev_ag not in seen:
            assert pre_c["has_acted"][prev_ag] is False
        seen.add(prev_ag)

        assert post_c["has_acted"][prev_ag] is True
        assert post_c["last_actions_idx"][prev_ag] == act
        assert post_c["last_actions_onehot"][prev_ag][act] == 1.0
        assert float(np.sum(post_c["last_actions_onehot"][prev_ag])) == 1.0
        assert np.allclose(post_c["last_obs"][prev_ag], prev_obs)

        obs = info["next_obs"]
        mask = info["next_mask"]

    assert len(seen) >= 2
    print("[test_joint_action_cache_wrapper] passed.")


if __name__ == "__main__":
    test_mode_b_vs_mode_a_middle_insertion()
    test_terminated_all_ones_vs_truncated_hard_mask()
    test_multiscale_aec_iter_and_bit_equivalence()
    test_joint_action_cache_wrapper()
