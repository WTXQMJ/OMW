"""Masked random stress test, shape generalization, determinism, and SPS benchmark."""

import time
from typing import List, Tuple
import numpy as np

from config.env_config import EnvConfig
from config.scenario_schema import ItemSpec, ScenarioConfig, build_default_26_item_scenario
from env.omw_env import OMWEnv


def _sample_masked_action(rng: np.random.Generator, mask: np.ndarray) -> int:
    legal = np.flatnonzero(mask == 1)
    assert len(legal) >= 1, f"Empty legal action mask: {mask}"
    return int(rng.choice(legal))


def _check_obs_bounds(obs: np.ndarray, name: str) -> None:
    assert not np.any(np.isnan(obs)), f"NaN detected in {name}"
    assert not np.any(np.isinf(obs)), f"Inf detected in {name}"
    assert np.all((obs >= -1.0 - 1e-6) & (obs <= 1.0 + 1e-6)), (
        f"Out-of-bounds value in {name}: min={obs.min()}, max={obs.max()}"
    )


def test_random_mask_100_episodes() -> None:
    """Run 100 episodes with Masked Random Agent and verify 0 deadlocks & bounds."""
    cfg = EnvConfig(enable_invariants=True, enable_trace=False)
    env = OMWEnv(scenario=build_default_26_item_scenario(), cfg=cfg)
    rng = np.random.default_rng(42)

    total_valid = 0
    total_auto_skip = 0
    completed_eps = 0

    for ep in range(100):
        ag, obs, mask, info = env.reset(seed=1000 + ep, progress=0.5)
        while ag is not None:
            _check_obs_bounds(obs, f"obs_{ag}")
            _check_obs_bounds(info["global_state"], "s_global")

            act = _sample_masked_action(rng, mask)
            ag, _, info = env.step(ag, act)
            if ag is not None:
                obs = env.obs_builder.build(ag, env.current_eid, env.engine)
                mask = info["next_mask"]

        if info["terminated"] and not info["is_max_time_fail"]:
            completed_eps += 1
        total_valid += info["valid_steps"]
        total_auto_skip += info["auto_skip_steps"]

    assert total_valid > 0
    print(
        f"[test_random_mask_100_episodes] passed: 100 eps, completed={completed_eps}/100, "
        f"valid_steps={total_valid}, auto_skip={total_auto_skip}"
    )


def test_scale_generalization_26_vs_260() -> None:
    """Verify observation and global state shapes stay identical from 26 to 260 items."""
    cfg = EnvConfig(enable_invariants=True)
    sc_26 = build_default_26_item_scenario()

    items_260: List[ItemSpec] = []
    edges_260: List[Tuple[int, int]] = []
    for rep in range(10):
        offset = rep * 26
        for it in sc_26.items:
            items_260.append(
                ItemSpec(
                    item_id=offset + it.item_id,
                    spec_name=it.spec_name,
                    is_special=it.is_special,
                    mold_type=it.mold_type,
                    proc_time=it.proc_time,
                    cure_time=it.cure_time,
                    hoist_time=it.hoist_time,
                    volume=it.volume,
                    weight=it.weight,
                    due_date=it.due_date * 10.0,
                )
            )
        for u, v in sc_26.edges:
            edges_260.append((offset + u, offset + v))

    sc_260 = ScenarioConfig(
        name="scale_260",
        items=items_260,
        edges=edges_260,
        mold_group_map=sc_26.mold_group_map,
        mold_group_totals=sc_26.mold_group_totals,
        t_deadline=sc_26.t_deadline * 10.0,
    )

    env_26 = OMWEnv(sc_26, cfg)
    env_260 = OMWEnv(sc_260, cfg)

    ag1, obs1, mask1, info1 = env_26.reset(seed=7)
    ag2, obs2, mask2, info2 = env_260.reset(seed=7)
    assert ag1 == ag2 == "PA"
    assert obs1.shape == obs2.shape == (7 + 4 * cfg.k_window,)
    assert mask1.shape == mask2.shape == (cfg.k_window + 1,)
    assert info1["global_state"].shape == info2["global_state"].shape == (25,)
    print("[test_scale_generalization_26_vs_260] passed.")


def test_deterministic_reproducibility() -> None:
    """Same seed + identical action sequence must yield zero error."""
    cfg = EnvConfig(enable_invariants=True)
    sc = build_default_26_item_scenario()

    def _rollout(seed: int) -> Tuple[float, float, int]:
        env = OMWEnv(sc, cfg)
        rng = np.random.default_rng(seed)
        ag, _, mask, info = env.reset(seed=seed)
        while ag is not None:
            act = _sample_masked_action(rng, mask)
            ag, _, info = env.step(ag, act)
            if ag is not None:
                obs = env.obs_builder.build(ag, env.current_eid, env.engine)
                mask = info["next_mask"]
        return info["total_cost"], info["t_now"], info["valid_steps"]

    r1 = _rollout(12345)
    r2 = _rollout(12345)
    assert abs(r1[0] - r2[0]) == 0.0
    assert abs(r1[1] - r2[1]) == 0.0
    assert r1[2] == r2[2]
    print("[test_deterministic_reproducibility] passed.")


def test_engine_throughput_sps() -> None:
    """Measure pure engine throughput (invariants=False, trace=False)."""
    cfg = EnvConfig(enable_invariants=False, enable_trace=False)
    env = OMWEnv(build_default_26_item_scenario(), cfg)
    rng = np.random.default_rng(99)

    steps = 0
    t0 = time.perf_counter()
    ep = 0
    while steps < 5000:
        ag, _, mask, info = env.reset(seed=ep)
        while ag is not None:
            act = _sample_masked_action(rng, mask)
            ag, _, info = env.step(ag, act)
            if ag is not None:
                obs = env.obs_builder.build(ag, env.current_eid, env.engine)
                mask = info["next_mask"]
            steps += 1
        ep += 1
    elapsed = time.perf_counter() - t0
    sps = steps / max(elapsed, 1e-9)
    print(f"[test_engine_throughput_sps] {steps} valid steps in {elapsed:.3f}s -> {sps:.1f} SPS")
    assert sps >= 1000.0, f"Throughput below 1000 SPS threshold: {sps:.1f}"


if __name__ == "__main__":
    test_random_mask_100_episodes()
    test_scale_generalization_26_vs_260()
    test_deterministic_reproducibility()
    test_engine_throughput_sps()
