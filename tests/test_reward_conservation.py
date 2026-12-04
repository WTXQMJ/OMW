"""Reward conservation, PBRS anti-hacking, and failure potential freeze tests."""

import numpy as np

from config.env_config import EnvConfig
from config.scenario_schema import build_default_26_item_scenario
from env.omw_env import OMWEnv
from env.state_arrays import STATUS_FACTORY, STATUS_POOL, STATUS_SITE_BUF, STATUS_TRUCK_SITE


def test_three_agent_cost_conservation_50_episodes() -> None:
    """At alpha=0, each agent's cumulative monetary reward must equal -TPC_env (<1e-6)."""
    sc = build_default_26_item_scenario()
    rng = np.random.default_rng(2026)

    for ep in range(50):
        # Cover both normal completion (1.8x) and forced max_time failure (0.2x)
        mult = 0.2 if ep % 5 == 0 else 1.8
        cfg = EnvConfig(
            enable_invariants=True,
            alpha_init=0.0,
            max_time_multiplier=mult,
        )
        env = OMWEnv(sc, cfg)
        ag, _, mask, info = env.reset(seed=ep, progress=1.0)

        agent_returns = {"PA": 0.0, "TA": 0.0, "AA": 0.0}
        participated = {ag} if ag is not None else set()

        while ag is not None:
            legal = np.flatnonzero(mask == 1)
            act = int(rng.choice(legal))
            ag, transitions, info = env.step(ag, act)
            for t_ag, (rew, _, _, _, _) in transitions.items():
                agent_returns[t_ag] += rew
            if ag is not None:
                participated.add(ag)
                mask = info["next_mask"]

        tpc_env = info["total_cost"]
        for p_ag in participated:
            reconstructed_cost = -agent_returns[p_ag] * cfg.reference_core_cost
            err = abs(reconstructed_cost - tpc_env)
            assert err < 1e-6, (
                f"Episode {ep} agent {p_ag} conservation error {err:.9f}: "
                f"reconstructed={reconstructed_cost:.6f} vs TPC_env={tpc_env:.6f}"
            )

    print("[test_three_agent_cost_conservation_50_episodes] passed 50 episodes (< 1e-6).")


def test_pbrs_anti_hacking_and_failure_freeze() -> None:
    """Verify Phi(4->5)==0, QC rollback dPhi<0, and max_time failure shaping==0."""
    sc = build_default_26_item_scenario()
    cfg_norm = EnvConfig(enable_invariants=False, alpha_init=0.2)
    env = OMWEnv(sc, cfg_norm)
    env.reset(seed=0, progress=0.0)

    # 1. Unload from truck (4) to site buffer (5) -> delta Phi must be 0.0
    env.engine.state.status[0] = STATUS_TRUCK_SITE
    phi_before_unload = env._compute_phi()
    env.engine.state.status[0] = STATUS_SITE_BUF
    phi_after_unload = env._compute_phi()
    assert abs(phi_after_unload - phi_before_unload) < 1e-12, (
        "Unload 4->5 must yield zero potential gain"
    )

    # 2. QC rollback (2 or 4 -> 0) -> delta Phi must be strictly negative
    env.engine.state.status[1] = STATUS_FACTORY
    phi_before_qc = env._compute_phi()
    env.engine.state.status[1] = STATUS_POOL
    phi_after_qc = env._compute_phi()
    assert phi_after_qc < phi_before_qc, "QC rollback must decrease potential"

    # 3. max_time failure termination -> terminal step shaping must be strictly 0.0
    cfg_fail = EnvConfig(
        enable_invariants=True,
        alpha_init=0.2,
        max_time_multiplier=0.05,  # Force immediate max_time fail
    )
    env_fail = OMWEnv(sc, cfg_fail)
    rng = np.random.default_rng(1)
    ag, _, mask, info = env_fail.reset(seed=1, progress=0.0)
    last_transitions = {}
    while ag is not None:
        legal = np.flatnonzero(mask == 1)
        act = int(rng.choice(legal))
        ag, last_transitions, info = env_fail.step(ag, act)
        mask = info["next_mask"]

    assert info["is_max_time_fail"] is True
    # Compare terminal rewards with alpha=0.0 under identical seed & actions
    cfg_zero = EnvConfig(
        enable_invariants=True,
        alpha_init=0.0,
        max_time_multiplier=0.05,
    )
    env_zero = OMWEnv(sc, cfg_zero)
    rng_z = np.random.default_rng(1)
    ag_z, _, mask_z, info_z = env_zero.reset(seed=1, progress=0.0)
    last_trans_z = {}
    while ag_z is not None:
        legal_z = np.flatnonzero(mask_z == 1)
        act_z = int(rng_z.choice(legal_z))
        ag_z, last_trans_z, info_z = env_zero.step(ag_z, act_z)
        mask_z = info_z["next_mask"]

    for t_ag, (rew, _, _, _, _) in last_transitions.items():
        rew_z = last_trans_z[t_ag][0]
        assert abs(rew - rew_z) < 1e-9, (
            f"Terminal shaping not frozen for {t_ag}: alpha=0.2 ({rew}) vs alpha=0 ({rew_z})"
        )

    print("[test_pbrs_anti_hacking_and_failure_freeze] passed.")


if __name__ == "__main__":
    test_three_agent_cost_conservation_50_episodes()
    test_pbrs_anti_hacking_and_failure_freeze()
