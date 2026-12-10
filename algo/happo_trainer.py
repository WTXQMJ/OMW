"""
[FILE_MANIFEST]
Algorithm       : Event-Causal Aligned Async-HAPPO
Role            : Phase 2A 异构智能体顺序信用分配强基线（解决异步三轨不等长 M_factor 对齐）
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/omw_aec_env.py
  - algo/base_trainer.py, algo/async_buffer.py, algo/mappo_unified_trainer.py, algo/registry.py
  - utils/runtime_guard.py, utils/logger.py, utils/plotter.py
  - models/pa_network.py, models/mlp_actor.py, models/central_critic.py
Dedicated Files :
  - algo/happo_trainer.py
Outputs         :
  - results/happo*_{ts}/checkpoints/{latest.pt, best_tpc.pt}
  - results/happo*_{ts}/logs/{train_metrics.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

事件因果对齐版 Async-HAPPO 训练器：按全局事件序号对齐他方最近决策索引并顺序传递裁剪重要性因子 M_factor。
"""

import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algo.async_buffer import AGENTS
from algo.mappo_unified_trainer import UnifiedMAPPOPolicy, UnifiedMAPPOTrainer
from algo.registry import register_algo
from config.env_config import EnvConfig
from config.train_config import TrainConfig
from utils.runtime_guard import RuntimeGuard


class HAPPOPolicy(UnifiedMAPPOPolicy):
    """Async-HAPPO 策略封装（与统一版 MAPPO 共享异构 Actor 与集中式 PopArt Critic）。"""


class AsyncHAPPOTrainer(UnifiedMAPPOTrainer):
    """事件因果对齐版 Async-HAPPO 训练器：随机打乱更新顺序并按因果索引传递裁剪 M_factor。"""

    requires_joint_cache: bool = False

    def __init__(
        self,
        policy: HAPPOPolicy,
        train_cfg: TrainConfig,
        env_cfg: EnvConfig,
        obs_spec: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            policy=policy,
            train_cfg=train_cfg,
            env_cfg=env_cfg,
            obs_spec=obs_spec,
        )
        # 因果索引表：_causal_peer_idx[ag][peer] 记录 ag 每条轨迹对应的 peer 最近一次 rollout 索引（-1 表未行动）
        self._causal_peer_idx: Dict[str, Dict[str, List[int]]] = {}
        self._rollout_counts: Dict[str, int] = {}
        self._reset_causal_meta()

    def _reset_causal_meta(self) -> None:
        """重置当前批次的跨智能体事件因果索引缓存。"""
        self._causal_peer_idx = {
            ag: {peer: [] for peer in AGENTS if peer != ag} for ag in AGENTS
        }
        self._rollout_counts = {ag: 0 for ag in AGENTS}

    def collect_rollout(
        self,
        env: Any,
        num_episodes: int,
        start_episode: int,
        total_episodes: int,
        base_seed: int,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """采集完整回合轨迹并同步记录每步对应的另两方最近一次因果决策索引。"""
        self._reset_causal_meta()

        tpcs: List[float] = []
        makespans: List[float] = []
        completions: List[float] = []
        valid_steps: List[float] = []
        ep_returns: List[float] = []
        act_counts: Dict[str, int] = {ag: 0 for ag in AGENTS}
        wait_counts: Dict[str, int] = {ag: 0 for ag in AGENTS}
        last_alpha = 0.0
        last_soft_mask_on = False

        append_id = self.train_cfg.critic_mode == "shared_onehot"
        is_aec = hasattr(env, "reset_async") and hasattr(env, "step_async")
        base_env = getattr(env, "unwrapped", env)

        for ep_offset in range(num_episodes):
            ep_idx = start_episode + ep_offset
            progress = min(1.0, float(ep_idx) / float(max(1, total_episodes)))
            ep_seed = base_seed + ep_idx

            self.buffer.reset_episode_state()
            ep_last_peer_idx: Dict[str, int] = {ag: -1 for ag in AGENTS}

            if is_aec:
                ag, obs, mask, info = env.reset_async(seed=ep_seed, progress=progress)
            else:
                ag, obs, mask, info = env.reset(seed=ep_seed, progress=progress)
            last_alpha = float(base_env.alpha)
            last_soft_mask_on = bool(base_env.soft_mask_on)
            ep_return = 0.0

            while ag is not None:
                assert obs is not None and mask is not None
                state = (
                    env.global_state(append_agent_id=append_id)
                    if is_aec
                    else env.get_global_state(append_agent_id=append_id)
                )
                act, logp, val = self.policy.act_with_value(
                    ag, obs, state, mask, deterministic=False
                )
                act_counts[ag] += 1
                if act == 0:
                    wait_counts[ag] += 1

                # 在记录动作的同时绑定另两方本局最近一次决策的 rollout 全局下标
                for peer in AGENTS:
                    if peer != ag:
                        self._causal_peer_idx[ag][peer].append(ep_last_peer_idx[peer])
                cur_rollout_idx = self._rollout_counts[ag]
                ep_last_peer_idx[ag] = cur_rollout_idx
                self._rollout_counts[ag] = cur_rollout_idx + 1

                self.buffer.record_action(ag, obs, state, mask, act, logp, val)

                next_ag, transitions, info = (
                    env.step_async(ag, act) if is_aec else env.step(ag, act)
                )
                for t_ag, (rew, _, _, terminated, _truncated) in transitions.items():
                    ep_return += float(rew)
                    self.buffer.close_transition(t_ag, rew, bool(terminated))

                ag = next_ag
                if ag is not None:
                    obs = info["next_obs"]
                    mask = info["next_mask"]

            terminated = bool(info["terminated"])
            last_values: Optional[Dict[str, float]] = None
            if not terminated:
                last_values = {}
                for b_ag in AGENTS:
                    s_end = base_env.obs_builder.build_global_state(
                        base_env.engine,
                        active_agent=b_ag,
                        entity_id=0,
                        append_agent_id=append_id,
                    )
                    last_values[b_ag] = self.policy.get_value(s_end, b_ag)

            self.buffer.finish_episode(terminated=terminated, last_values=last_values)
            tpcs.append(float(info["total_cost"]))
            makespans.append(float(info["t_now"]))
            completions.append(
                1.0 if (terminated and not bool(info["is_max_time_fail"])) else 0.0
            )
            valid_steps.append(float(info["valid_steps"]))
            ep_returns.append(ep_return)

        return {
            "rollout_mean_tpc": float(np.mean(tpcs)),
            "rollout_completion_rate": float(np.mean(completions)),
            "rollout_mean_makespan_h": float(np.mean(makespans)),
            "rollout_mean_valid_steps": float(np.mean(valid_steps)),
            "mean_ep_return": float(np.mean(ep_returns)),
            "alpha": float(last_alpha),
            "soft_mask_on": 1.0 if last_soft_mask_on else 0.0,
            "pa_wait_ratio": float(wait_counts["PA"] / max(1, act_counts["PA"])),
            "ta_hold_ratio": float(wait_counts["TA"] / max(1, act_counts["TA"])),
            "aa_idle_ratio": float(wait_counts["AA"] / max(1, act_counts["AA"])),
        }

    def _extract_agent_tensors(self, agent_id: str) -> Dict[str, torch.Tensor]:
        """从 AsyncMAPPOBuffer 提取单个智能体的全量张量与标准化优势。"""
        bucket = self.buffer._rollout[agent_id]
        obs = np.concatenate(bucket["obs"], axis=0)
        state = np.concatenate(bucket["state"], axis=0)
        mask = np.concatenate(bucket["mask"], axis=0)
        action = np.concatenate(bucket["action"], axis=0)
        log_prob = np.concatenate(bucket["log_prob"], axis=0)
        returns = np.concatenate(bucket["return"], axis=0)
        advantages = np.concatenate(bucket["advantage"], axis=0)

        if self.train_cfg.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - float(np.mean(advantages))) / (
                float(np.std(advantages)) + 1e-8
            )

        return {
            "obs": torch.as_tensor(obs, dtype=torch.float32, device=self.device),
            "state": torch.as_tensor(state, dtype=torch.float32, device=self.device),
            "mask": torch.as_tensor(mask, dtype=torch.int8, device=self.device),
            "action": torch.as_tensor(action, dtype=torch.long, device=self.device),
            "old_logp": torch.as_tensor(
                log_prob, dtype=torch.float32, device=self.device
            ),
            "returns": torch.as_tensor(
                returns, dtype=torch.float32, device=self.device
            ),
            "advantages": torch.as_tensor(
                advantages, dtype=torch.float32, device=self.device
            ),
        }

    def update(
        self, runtime_guard: Optional[RuntimeGuard] = None
    ) -> Dict[str, float]:
        """按随机打乱的智能体顺序执行 HAPPO 更新，并按因果索引将裁剪重要性比乘入后续方 M_factor。"""
        guard = runtime_guard if runtime_guard is not None else RuntimeGuard()
        named_mods = self.get_named_modules()
        grad_scale = float(self.current_scale_grad_factor)
        clip_m = float(self.train_cfg.happo_clip_m)

        # 预先打包三方全量张量与初始 M_factor = 1.0
        agent_data: Dict[str, Dict[str, torch.Tensor]] = {}
        m_factors: Dict[str, torch.Tensor] = {}
        for ag in AGENTS:
            if self.buffer.size(ag) > 0:
                agent_data[ag] = self._extract_agent_tensors(ag)
                n_ag = int(agent_data[ag]["action"].shape[0])
                m_factors[ag] = torch.ones(n_ag, dtype=torch.float32, device=self.device)

        agent_order = list(AGENTS)
        random.shuffle(agent_order)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        n_updates = 0
        kl_early_stops = 0
        agent_policy_loss: Dict[str, float] = {ag: 0.0 for ag in AGENTS}
        agent_updates: Dict[str, int] = {ag: 0 for ag in AGENTS}
        health_ok = True
        health_error = ""

        for pos, ag in enumerate(agent_order):
            if not health_ok or ag not in agent_data:
                continue

            data = agent_data[ag]
            obs_all = data["obs"]
            state_all = data["state"]
            mask_all = data["mask"]
            act_all = data["action"]
            old_logp_all = data["old_logp"]
            ret_all = data["returns"]
            weighted_adv_all = m_factors[ag] * data["advantages"]
            n_samples = int(act_all.shape[0])

            actor = self.policy.actors[ag]
            actor_opt = self.actor_optimizers[ag]
            actor.train()
            self.policy.critic.train()

            if self.policy.critic.use_popart:
                self.policy.critic.update_popart(ret_all, agent_id=ag)

            effective_mb = max(1, min(self.train_cfg.num_mini_batches, n_samples))
            batch_size = max(1, n_samples // effective_mb)

            for _ in range(self.train_cfg.ppo_epochs):
                perm = torch.randperm(n_samples, device=self.device)
                epoch_kl_sum = 0.0
                epoch_mb_cnt = 0

                for start in range(0, n_samples, batch_size):
                    idx = perm[start : start + batch_size]
                    if len(idx) == 0:
                        continue

                    obs_b = obs_all[idx]
                    state_b = state_all[idx]
                    mask_b = mask_all[idx]
                    act_b = act_all[idx]
                    old_logp_b = old_logp_all[idx]
                    ret_b = ret_all[idx]
                    adv_b = weighted_adv_all[idx]

                    dist = actor.get_dist(obs_b, mask_b)
                    new_logp = dist.log_prob(act_b)
                    entropy = dist.entropy().mean()

                    log_ratio = new_logp - old_logp_b
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv_b
                    surr2 = (
                        torch.clamp(
                            ratio,
                            1.0 - self.train_cfg.ppo_clip,
                            1.0 + self.train_cfg.ppo_clip,
                        )
                        * adv_b
                    )
                    policy_loss = -torch.min(surr1, surr2).mean()
                    actor_loss = policy_loss - self.train_cfg.entropy_coef * entropy

                    actor_opt.zero_grad()
                    (grad_scale * actor_loss).backward()
                    actor_grad_norm = float(
                        nn.utils.clip_grad_norm_(
                            actor.parameters(), self.train_cfg.max_grad_norm
                        ).item()
                    )

                    v_pred_norm = self.policy.critic(state_b, agent_id=ag).squeeze(-1)
                    target_norm = self.policy.critic.normalize_target(
                        ret_b, agent_id=ag
                    )
                    if self.train_cfg.use_huber_loss:
                        value_loss = F.smooth_l1_loss(
                            v_pred_norm, target_norm, beta=self.train_cfg.huber_delta
                        )
                    else:
                        value_loss = 0.5 * F.mse_loss(v_pred_norm, target_norm)

                    self.critic_optimizer.zero_grad()
                    (grad_scale * self.train_cfg.value_loss_coef * value_loss).backward()
                    critic_grad_norm = float(
                        nn.utils.clip_grad_norm_(
                            self.policy.critic.parameters(),
                            self.train_cfg.max_grad_norm,
                        ).item()
                    )

                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())

                    ok, err_msg = guard.check_health(
                        losses={
                            "policy_loss": float(policy_loss.item()),
                            "value_loss": float(value_loss.item()),
                            "entropy": float(entropy.item()),
                            "approx_kl": approx_kl,
                        },
                        grad_norms={
                            f"{ag}_actor": actor_grad_norm,
                            "critic": critic_grad_norm,
                        },
                        critic_outputs=[v_pred_norm],
                        named_modules=named_mods,
                    )
                    if not ok:
                        actor_opt.zero_grad()
                        self.critic_optimizer.zero_grad()
                        health_ok = False
                        health_error = err_msg
                        break

                    actor_opt.step()
                    self.critic_optimizer.step()

                    total_policy_loss += float(policy_loss.item())
                    total_value_loss += float(value_loss.item())
                    total_entropy += float(entropy.item())
                    total_kl += approx_kl
                    n_updates += 1
                    agent_policy_loss[ag] += float(policy_loss.item())
                    agent_updates[ag] += 1
                    epoch_kl_sum += approx_kl
                    epoch_mb_cnt += 1

                if not health_ok:
                    break
                if (
                    self.train_cfg.target_kl > 0.0
                    and epoch_mb_cnt > 0
                    and (epoch_kl_sum / epoch_mb_cnt) > self.train_cfg.target_kl
                ):
                    kl_early_stops += 1
                    break

            if not health_ok:
                break

            # 本智能体更新完毕：计算裁剪重要性采样比并按因果索引乘入后续待更新方的 M_factor
            with torch.no_grad():
                actor.eval()
                new_dist_all = actor.get_dist(obs_all, mask_all)
                new_logp_all = new_dist_all.log_prob(act_all)
                imp_ratio = torch.clamp(
                    torch.exp(new_logp_all - old_logp_all),
                    1.0 - clip_m,
                    1.0 + clip_m,
                )

                for next_ag in agent_order[pos + 1 :]:
                    if next_ag not in m_factors:
                        continue
                    peer_indices = self._causal_peer_idx[next_ag][ag]
                    if len(peer_indices) != int(m_factors[next_ag].shape[0]):
                        continue
                    idx_t = torch.as_tensor(
                        peer_indices, dtype=torch.long, device=self.device
                    )
                    valid_mask = idx_t >= 0
                    if torch.any(valid_mask):
                        m_factors[next_ag][valid_mask] *= imp_ratio[idx_t[valid_mask]]

        self.buffer.clear()
        self._reset_causal_meta()
        self.last_health_error = health_error
        denom = max(1, n_updates)
        return {
            "policy_loss": total_policy_loss / denom,
            "value_loss": total_value_loss / denom,
            "critic_loss": total_value_loss / denom,
            "pa_actor_loss": agent_policy_loss["PA"] / max(1, agent_updates["PA"]),
            "ta_actor_loss": agent_policy_loss["TA"] / max(1, agent_updates["TA"]),
            "aa_actor_loss": agent_policy_loss["AA"] / max(1, agent_updates["AA"]),
            "entropy": total_entropy / denom,
            "approx_kl": total_kl / denom,
            "kl_early_stops": float(kl_early_stops),
            "health_ok": 1.0 if health_ok else 0.0,
        }


register_algo(
    name="happo",
    trainer_cls=AsyncHAPPOTrainer,
    policy_cls=HAPPOPolicy,
    requires_joint_cache=False,
    paradigm="on_policy",
    description="Event-causal aligned Async-HAPPO with clipped M_factor propagation.",
)
