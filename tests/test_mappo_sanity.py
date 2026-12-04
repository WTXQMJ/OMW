"""Sanity check for AsyncMAPPOBuffer, MAPPOTrainer, PopArt, and Checkpoint round-trip."""

import math
from pathlib import Path

import numpy as np
import torch

from algo.mappo_trainer import MAPPOPolicy, MAPPOTrainer
from config.env_config import CHECKPOINT_DIR, EnvConfig
from config.scenario_schema import ItemSpec, ScenarioConfig
from config.train_config import TrainConfig
from env.omw_env import OMWEnv


def _build_3_item_scenario() -> ScenarioConfig:
    items = [
        ItemSpec(
            item_id=i,
            spec_name="9.4*2.0",
            is_special=False,
            mold_type=0,
            proc_time=4.0,
            cure_time=12.0,
            hoist_time=0.5,
            volume=5.0,
            weight=12000.0,
            due_date=60.0 + i * 10.0,
        )
        for i in range(3)
    ]
    return ScenarioConfig(
        name="mappo_sanity_3",
        items=items,
        edges=[(0, 1), (1, 2)],
        mold_group_map=[0],
        mold_group_totals=[2],
        m_beds=2,
        v_total=2,
        initial_site_cap=2,
        ext_windows=[],
        site_cap_events=[],
        t_deadline=120.0,
        total_prod_cost_ref=50000.0,
        c_late_cap=25000.0,
        c_site_max_ref=2,
        c_inv_ref=3,
    )


def test_mappo_3_item_sanity_and_checkpoint() -> None:
    """Run multi-episode MAPPO updates on a 3-item scenario and verify PopArt & checkpoints."""
    torch.manual_seed(42)
    np.random.seed(42)

    scenario = _build_3_item_scenario()
    env_cfg = EnvConfig(
        enable_invariants=True,
        c_site_max=2,
        v_total=2,
        t_transit=1.0,
        t_deadline=120.0,
    )
    train_cfg = TrainConfig(
        rollout_episodes=8,
        total_episodes=48,
        ppo_epochs=4,
        num_mini_batches=2,
        hidden_dims=(64, 64),
        seed=42,
    )

    env = OMWEnv(scenario, env_cfg)
    policy = MAPPOPolicy(env_cfg, train_cfg)
    trainer = MAPPOTrainer(policy, train_cfg, env_cfg)

    n_updates = train_cfg.total_episodes // train_cfg.rollout_episodes
    last_rollout = {}
    last_stats = {}
    for upd in range(n_updates):
        ep_start = upd * train_cfg.rollout_episodes
        last_rollout = trainer.collect_rollout(
            env=env,
            num_episodes=train_cfg.rollout_episodes,
            start_episode=ep_start,
            total_episodes=train_cfg.total_episodes,
            base_seed=train_cfg.seed,
        )
        last_stats = trainer.update()
        for k, v in last_stats.items():
            assert math.isfinite(v), f"Non-finite training stat {k}={v}"

    # Verify finite parameters and PopArt stats updated
    for ag, net in policy.actors.items():
        for name, p in net.named_parameters():
            assert torch.isfinite(p).all(), f"NaN/Inf in {ag}.{name}"
    assert torch.isfinite(policy.critic.v_out.mu).all()
    assert torch.isfinite(policy.critic.v_out.sigma).all()
    assert torch.any(policy.critic.v_out.mu != 0.0), "PopArt mu was not updated!"

    # Verify deterministic rollout completes 100%
    ag, obs, mask, info = env.reset(seed=999, progress=1.0)
    while ag is not None:
        assert obs is not None and mask is not None
        act = policy.select_action(ag, obs, mask, deterministic=True)
        ag, _, info = env.step(ag, act)
        if ag is not None:
            obs = info["next_obs"]
            mask = info["next_mask"]
    assert info["terminated"] and not info["is_max_time_fail"], (
        f"Sanity policy failed to finish 3-item scenario: t_now={info['t_now']}"
    )

    # Verify full checkpoint save / reload equivalence
    ckpt_path = CHECKPOINT_DIR / "_sanity_tmp.pt"
    try:
        trainer.save_checkpoint(
            ckpt_path,
            episode=train_cfg.total_episodes,
            progress=1.0,
            best_eval_tpc=info["total_cost"],
        )
        reloaded = MAPPOPolicy.from_checkpoint(ckpt_path, env_cfg=env_cfg, train_cfg=train_cfg)
        assert torch.allclose(
            policy.critic.v_out.mu, reloaded.critic.v_out.mu
        ), "PopArt mu mismatch after checkpoint reload"
        assert torch.allclose(
            policy.critic.v_out.sigma, reloaded.critic.v_out.sigma
        ), "PopArt sigma mismatch after checkpoint reload"

        dummy_obs = torch.randn(4, 7 + 4 * env_cfg.k_window, device=policy.device)
        with torch.no_grad():
            orig_logits = policy.actors["PA"](dummy_obs)
            new_logits = reloaded.actors["PA"](dummy_obs)
        assert torch.allclose(orig_logits, new_logits), "Actor logits mismatch after reload"

        trainer2 = MAPPOTrainer(reloaded, train_cfg, env_cfg)
        meta = trainer2.load_checkpoint(ckpt_path)
        assert meta["episode"] == train_cfg.total_episodes
    finally:
        if ckpt_path.exists():
            ckpt_path.unlink()

    print(
        f"[test_mappo_3_item_sanity_and_checkpoint] passed: "
        f"updates={n_updates}, rollout_TPC={last_rollout['rollout_mean_tpc']:.2f}, "
        f"eval_TPC={info['total_cost']:.2f}, popart_mu={policy.critic.v_out.mu.tolist()}"
    )


if __name__ == "__main__":
    test_mappo_3_item_sanity_and_checkpoint()
