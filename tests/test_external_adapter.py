"""外部 MARL 库桥接器单测：验证标准 PettingZoo AEC 迭代契约、Flat-Box 空间包含性与同构零填充模式。"""

import numpy as np

from config.env_config import EnvConfig, PROJECT_ROOT
from config.scenario_schema import apply_scenario_cost_rates, load_scenario_json
from env_wrappers.external_lib_adapter import ExternalMARLAdapter


def _run_aec_episode(aec_env, rng: np.random.Generator, is_padded: bool, flat_spaces: dict) -> int:
    """使用标准 PettingZoo agent_iter() 完整运行 1 局并逐帧校验空间包含性与合法掩码。"""
    aec_env.reset(seed=42, options={"progress": 1.0})
    steps = 0
    for agent in aec_env.agent_iter():
        obs_dict, _rew, term, trunc, _info = aec_env.last()
        assert obs_dict is not None, f"agent={agent} 返回空观测"
        if is_padded:
            assert flat_spaces["padded_observation_space"].contains(obs_dict), (
                f"同构观测越界: agent={agent}"
            )
            native_act_dim = int(flat_spaces["obs_spec"]["act_dims"][agent])
            pad_mask = obs_dict["action_mask"]
            # 确认填充动作位掩码严格恒为 0
            if native_act_dim < len(pad_mask):
                assert np.all(pad_mask[native_act_dim:] == 0), (
                    f"填充位掩码非零: agent={agent}, mask={pad_mask}"
                )
        else:
            assert flat_spaces["per_agent_observation_spaces"][agent].contains(obs_dict), (
                f"异构观测越界: agent={agent}"
            )

        g_state = aec_env.state()
        assert flat_spaces["global_state_space"].contains(g_state), "全局状态越界"

        if term or trunc:
            aec_env.step(None)
        else:
            mask = obs_dict["action_mask"]
            legal = np.flatnonzero(mask > 0)
            assert len(legal) >= 1, f"无合法动作: agent={agent}"
            act = int(rng.choice(legal))
            assert aec_env.action_spaces[agent].contains(act)
            aec_env.step(act)
            steps += 1

    # 校验底层 5 大物理守恒
    aec_env.engine.state.check_invariants()
    return steps


def test_external_adapter_heterogeneous_and_padded() -> None:
    """在 mini_6、base_26、scale_60 与 mode_a 下全面验证 ExternalMARLAdapter 契约。"""
    rng = np.random.default_rng(123)
    scenarios_dir = PROJECT_ROOT / "configs" / "scenarios"

    for sc_name in ("mini_6.json", "base_26.json", "scale_60.json"):
        sc = load_scenario_json(scenarios_dir / sc_name)
        env_cfg = apply_scenario_cost_rates(EnvConfig(), sc)

        # 1. 原生异构 Flat-Box AEC 模式
        adapter_het = ExternalMARLAdapter(scenario=sc, cfg=env_cfg, obs_mode="mode_b")
        spaces_het = adapter_het.export_flat_spaces()
        assert spaces_het["max_obs_dim"] == 27
        assert spaces_het["max_act_dim"] == 6
        steps_het = _run_aec_episode(
            adapter_het.to_aec_env(pad_to_homogeneous=False),
            rng=rng,
            is_padded=False,
            flat_spaces=spaces_het,
        )
        assert steps_het > 0

        # 2. 同构零填充 Flat-Box AEC 模式（适配共享网络外部库）
        adapter_pad = ExternalMARLAdapter(
            scenario=sc, cfg=env_cfg, obs_mode="mode_b", pad_to_homogeneous=True
        )
        spaces_pad = adapter_pad.export_flat_spaces()
        steps_pad = _run_aec_episode(
            adapter_pad.to_aec_env(),
            rng=rng,
            is_padded=True,
            flat_spaces=spaces_pad,
        )
        assert steps_pad > 0

        print(
            f"[PASS] ExternalMARLAdapter ({sc.name}, N={sc.n_items}): "
            f"het_steps={steps_het}, pad_steps={steps_pad}"
        )

    # 3. 验证 mode_a 下动态维度导出（PA=52, TA=33, AA=33）
    sc_mini = load_scenario_json(scenarios_dir / "mini_6.json")
    adapter_a = ExternalMARLAdapter(
        scenario=sc_mini, cfg=EnvConfig(), obs_mode="mode_a", pad_to_homogeneous=True
    )
    spaces_a = adapter_a.export_flat_spaces()
    assert spaces_a["max_obs_dim"] == 52, f"mode_a max_obs_dim 错误: {spaces_a['max_obs_dim']}"
    steps_a = _run_aec_episode(
        adapter_a.to_aec_env(), rng=rng, is_padded=True, flat_spaces=spaces_a
    )
    assert steps_a > 0
    print(f"[PASS] ExternalMARLAdapter (mode_a padded): max_obs_dim=52, steps={steps_a}")


def main() -> None:
    test_external_adapter_heterogeneous_and_padded()
    print("[test_external_adapter] ALL PASSED")


if __name__ == "__main__":
    main()
