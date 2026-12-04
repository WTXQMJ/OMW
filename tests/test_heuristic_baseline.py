"""Heuristic baseline verification, zero-site-buffer通关, and trace ledger check."""

import numpy as np

from agents.heuristic_agent import HeuristicAgent
from config.env_config import EnvConfig
from config.scenario_schema import ItemSpec, ScenarioConfig, build_default_26_item_scenario
from env.omw_env import OMWEnv


def test_heuristic_vs_random_26_items() -> None:
    """Heuristic baseline must finish 100% and outperform random masked policy."""
    cfg = EnvConfig(enable_invariants=True, enable_trace=False)
    sc = build_default_26_item_scenario()
    env = OMWEnv(sc, cfg)
    agent = HeuristicAgent(k_window=cfg.k_window)

    ag, obs, mask, info = env.reset(seed=0, progress=1.0)
    while ag is not None:
        act = agent.select_action(ag, obs, mask)
        ag, _, info = env.step(ag, act)
        obs = info["next_obs"] if "next_obs" in info else None
        # Re-fetch obs from transitions or env.obs_builder when needed
        if ag is not None:
            obs = env.obs_builder.build(ag, env.current_eid, env.engine)
            mask = info["next_mask"]

    assert info["terminated"] and not info["is_max_time_fail"], (
        f"Heuristic failed to complete: t_now={info['t_now']}"
    )
    heuristic_tpc = info["total_cost"]

    rng = np.random.default_rng(7)
    random_tpcs = []
    for ep in range(10):
        ag, _, mask, r_info = env.reset(seed=ep + 10, progress=1.0)
        while ag is not None:
            legal = np.flatnonzero(mask == 1)
            act = int(rng.choice(legal))
            ag, _, r_info = env.step(ag, act)
            mask = r_info["next_mask"]
        random_tpcs.append(r_info["total_cost"])

    mean_rand_tpc = float(np.mean(random_tpcs))
    print(
        f"[test_heuristic_vs_random_26_items] Heuristic TPC={heuristic_tpc:.2f} "
        f"(t={info['t_now']:.1f}h) vs Mean Random TPC={mean_rand_tpc:.2f}"
    )
    assert heuristic_tpc < mean_rand_tpc, (
        f"Heuristic ({heuristic_tpc}) should outperform random ({mean_rand_tpc})"
    )


def test_zero_site_buffer_tail_order() -> None:
    """Verify 0-site-buffer + fractional tail order completes via JIT without deadlock."""
    cfg = EnvConfig(enable_invariants=True, c_site_max=0)
    items = [
        ItemSpec(
            item_id=i,
            spec_name="9.4*2.0",
            is_special=False,
            mold_type=0,
            proc_time=12.0,
            cure_time=0.0,
            hoist_time=0.5,
            volume=5.0,
            weight=12000.0,
            due_date=200.0,
        )
        for i in range(3)  # Truck holds 2 of 9.4*2.0 -> leaves 1 fractional tail item
    ]
    sc = ScenarioConfig(
        name="zero_site_tail_3",
        items=items,
        edges=[(0, 1), (1, 2)],
        mold_group_map=[0],
        mold_group_totals=[1],
        m_beds=1,
        v_total=2,
        initial_site_cap=0,
        t_deadline=200.0,
    )
    env = OMWEnv(sc, cfg)
    agent = HeuristicAgent(k_window=cfg.k_window)

    ag, obs, mask, info = env.reset(seed=1, progress=1.0)
    while ag is not None:
        act = agent.select_action(ag, obs, mask)
        ag, _, info = env.step(ag, act)
        if ag is not None:
            obs = env.obs_builder.build(ag, env.current_eid, env.engine)
            mask = info["next_mask"]

    assert info["terminated"] and not info["is_max_time_fail"]
    print(
        f"[test_zero_site_buffer_tail_order] passed: t_now={info['t_now']:.2f}h, "
        f"TPC={info['total_cost']:.2f}"
    )


def test_minimal_trace_ledger() -> None:
    """Verify enable_trace=True records complete audit trail matching total_cost."""
    cfg = EnvConfig(enable_invariants=True, enable_trace=True)
    items = [
        ItemSpec(
            item_id=i,
            spec_name="9.4*2.0",
            is_special=False,
            mold_type=0,
            proc_time=10.0,
            cure_time=24.0,
            hoist_time=0.5,
            volume=5.0,
            weight=12000.0,
            due_date=200.0,
        )
        for i in range(5)
    ]
    sc = ScenarioConfig(
        name="trace_audit_5",
        items=items,
        edges=[(0, 2), (1, 2), (2, 3), (3, 4)],
        mold_group_map=[0],
        mold_group_totals=[2],
        m_beds=2,
        v_total=4,
        initial_site_cap=2,
        t_deadline=200.0,
    )
    env = OMWEnv(sc, cfg)
    agent = HeuristicAgent(k_window=cfg.k_window)

    ag, obs, mask, info = env.reset(seed=0, progress=1.0)
    while ag is not None:
        act = agent.select_action(ag, obs, mask)
        ag, _, info = env.step(ag, act)
        if ag is not None:
            obs = env.obs_builder.build(ag, env.current_eid, env.engine)
            mask = info["next_mask"]

    breakdown_sum = sum(info["cost_breakdown"].values()) + info["trunc_fail_penalty"]
    assert abs(breakdown_sum - info["total_cost"]) < 1e-6, (
        f"Breakdown sum {breakdown_sum} != total_cost {info['total_cost']}"
    )
    assert len(env.engine.trace_log) > 0
    print(
        f"[test_minimal_trace_ledger] passed: trace_entries={len(env.engine.trace_log)}, "
        f"total_cost={info['total_cost']:.2f}, breakdown={info['cost_breakdown']}"
    )


if __name__ == "__main__":
    test_heuristic_vs_random_26_items()
    test_zero_site_buffer_tail_order()
    test_minimal_trace_ledger()
