"""
[FILE_MANIFEST]
Algorithm       : Unified MAPPO (CTDE Multi-Agent PPO)
Role            : Phase 2A On-Policy 基准对比底座与 4 组核心消融载体
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/omw_aec_env.py
  - algo/base_trainer.py, algo/async_buffer.py, algo/registry.py
  - utils/runtime_guard.py, utils/logger.py, utils/plotter.py
  - models/pa_network.py, models/mlp_actor.py, models/central_critic.py
Dedicated Files :
  - algo/mappo_unified_trainer.py
Outputs         :
  - results/mappo*_{ts}/checkpoints/{latest.pt, best_tpc.pt}
  - results/mappo*_{ts}/logs/{train_metrics.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

统一版 MAPPO 策略与训练器：继承 BaseMARLTrainer，支持动态 obs_spec、4 组消融与多规模梯度定标。
"""

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.base_policy import BasePolicy
from algo.async_buffer import AGENTS, AsyncMAPPOBuffer
from algo.base_trainer import BaseMARLTrainer, resolve_device
from algo.registry import register_algo
from config.env_config import EnvConfig
from config.train_config import TrainConfig
from models import build_actors, build_critic, resolve_obs_spec
from utils.runtime_guard import RuntimeGuard


class UnifiedMAPPOPolicy(BasePolicy):
    """支持动态 obs_spec（mode_a / w/o Pointer / 扩展观测）的集中式 CTDE 策略封装。"""

    def __init__(
        self,
        env_cfg: EnvConfig,
        train_cfg: TrainConfig,
        obs_spec: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.env_cfg = env_cfg
        self.train_cfg = train_cfg
        self.obs_spec = resolve_obs_spec(train_cfg, env_cfg, obs_spec)
        self.device = (
            device if device is not None else resolve_device(train_cfg.device)
        )

        self.actors: Dict[str, nn.Module] = {
            ag: net.to(self.device)
            for ag, net in build_actors(
                train_cfg, env_cfg, obs_spec=self.obs_spec
            ).items()
        }
        self.critic = build_critic(
            train_cfg, env_cfg, obs_spec=self.obs_spec
        ).to(self.device)

    @torch.no_grad()
    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> int:
        """按合法掩码前向推理并返回离散动作索引。"""
        actor = self.actors[agent_id]
        actor.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(mask, dtype=torch.int8, device=self.device)
        dist = actor.get_dist(obs_t, mask_t)
        if deterministic:
            return int(torch.argmax(dist.logits, dim=-1).item())
        return int(dist.sample().item())

    @torch.no_grad()
    def act_with_value(
        self,
        agent_id: str,
        obs: np.ndarray,
        state: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, float, float]:
        """采样动作并同时返回 (action, log_prob, 反归一化物理价值)。"""
        actor = self.actors[agent_id]
        actor.eval()
        self.critic.eval()

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(mask, dtype=torch.int8, device=self.device)

        dist = actor.get_dist(obs_t, mask_t)
        act_t = torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()
        log_prob = float(dist.log_prob(act_t).item())
        val_unnorm = float(self.critic.get_value(state_t, agent_id=agent_id).item())
        return int(act_t.item()), log_prob, val_unnorm

    @torch.no_grad()
    def get_value(self, state: np.ndarray, agent_id: str) -> float:
        """计算给定全局状态与智能体头部的反归一化价值估计。"""
        self.critic.eval()
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        return float(self.critic.get_value(state_t, agent_id=agent_id).item())

    def state_dict(self) -> Dict[str, Any]:
        """导出三方 Actor、Critic 权重及配置快照。"""
        return {
            "actors": {ag: net.state_dict() for ag, net in self.actors.items()},
            "critic": self.critic.state_dict(),
            "obs_spec": dict(self.obs_spec),
            "train_cfg": asdict(self.train_cfg),
            "env_cfg": asdict(self.env_cfg),
        }

    def load_state_dict(self, payload: Dict[str, Any], strict: bool = True) -> None:
        """加载三方 Actor 与集中式 Critic 权重。"""
        for ag in AGENTS:
            self.actors[ag].load_state_dict(payload["actors"][ag], strict=strict)
        self.critic.load_state_dict(payload["critic"], strict=strict)

    def save(self, path: Union[str, Path]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), target)

    def load(self, path: Union[str, Path]) -> None:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.load_state_dict(payload)

    @classmethod
    def from_checkpoint(
        cls,
        path: Union[str, Path],
        env_cfg: Optional[EnvConfig] = None,
        train_cfg: Optional[TrainConfig] = None,
        obs_spec: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> "UnifiedMAPPOPolicy":
        """从检查点自动恢复网络架构、obs_spec 与权重。"""
        target_dev = (
            device
            if device is not None
            else resolve_device(train_cfg.device if train_cfg is not None else "cpu")
        )
        payload = torch.load(Path(path), map_location=target_dev, weights_only=False)

        resolved_train_cfg = train_cfg
        if resolved_train_cfg is None and "train_cfg" in payload:
            valid_fields = set(TrainConfig.__dataclass_fields__.keys())
            cfg_dict = {
                k: v
                for k, v in dict(payload["train_cfg"]).items()
                if k in valid_fields
            }
            if "hidden_dims" in cfg_dict and isinstance(cfg_dict["hidden_dims"], list):
                cfg_dict["hidden_dims"] = tuple(cfg_dict["hidden_dims"])
            resolved_train_cfg = TrainConfig(**cfg_dict)
        if resolved_train_cfg is None:
            resolved_train_cfg = TrainConfig()

        resolved_env_cfg = env_cfg
        if resolved_env_cfg is None and "env_cfg" in payload:
            valid_env = set(EnvConfig.__dataclass_fields__.keys())
            env_dict = {
                k: v for k, v in dict(payload["env_cfg"]).items() if k in valid_env
            }
            if "potential_weights" in env_dict and isinstance(
                env_dict["potential_weights"], list
            ):
                env_dict["potential_weights"] = tuple(env_dict["potential_weights"])
            resolved_env_cfg = EnvConfig(**env_dict)
        if resolved_env_cfg is None:
            resolved_env_cfg = EnvConfig()

        resolved_obs_spec = obs_spec if obs_spec is not None else payload.get("obs_spec")
        policy = cls(
            resolved_env_cfg,
            resolved_train_cfg,
            obs_spec=resolved_obs_spec,
            device=target_dev,
        )
        policy.load_state_dict(payload)
        return policy


class UnifiedMAPPOTrainer(BaseMARLTrainer):
    """基于 BaseMARLTrainer 的统一版异步 MAPPO 训练器。"""

    requires_joint_cache: bool = False

    def __init__(
        self,
        policy: UnifiedMAPPOPolicy,
        train_cfg: TrainConfig,
        env_cfg: EnvConfig,
        obs_spec: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            policy=policy,
            train_cfg=train_cfg,
            env_cfg=env_cfg,
            obs_spec=obs_spec or policy.obs_spec,
        )
        self.policy: UnifiedMAPPOPolicy = policy
        self.actor_optimizers: Dict[str, torch.optim.Adam] = {
            ag: torch.optim.Adam(net.parameters(), lr=train_cfg.lr_actor, eps=1e-5)
            for ag, net in policy.actors.items()
        }
        self.critic_optimizer = torch.optim.Adam(
            policy.critic.parameters(), lr=train_cfg.lr_critic, eps=1e-5
        )
        self.buffer = AsyncMAPPOBuffer(
            gamma=train_cfg.gamma, gae_lambda=train_cfg.gae_lambda
        )

    def get_optimizers(self) -> List[torch.optim.Optimizer]:
        return [self.actor_optimizers[ag] for ag in AGENTS] + [self.critic_optimizer]

    def get_named_modules(self) -> Dict[str, nn.Module]:
        mods: Dict[str, nn.Module] = {ag: self.policy.actors[ag] for ag in AGENTS}
        mods["critic"] = self.policy.critic
        return mods

    def collect_rollout(
        self,
        env: Any,
        num_episodes: int,
        start_episode: int,
        total_episodes: int,
        base_seed: int,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """采集 num_episodes 个完整回合轨迹并严格按 terminated 保留 truncated Bootstrap。"""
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

    def update(
        self, runtime_guard: Optional[RuntimeGuard] = None
    ) -> Dict[str, float]:
        """执行分轨 MAPPO 更新（含 target_kl 早停、c_N 梯度缩放与 RuntimeGuard 体检）。"""
        guard = runtime_guard if runtime_guard is not None else RuntimeGuard()
        named_mods = self.get_named_modules()
        grad_scale = float(self.current_scale_grad_factor)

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

        for ag in AGENTS:
            if not health_ok or self.buffer.size(ag) == 0:
                continue

            actor = self.policy.actors[ag]
            actor_opt = self.actor_optimizers[ag]
            actor.train()
            self.policy.critic.train()

            if self.policy.critic.use_popart:
                all_rets = self.buffer.get_all_returns(ag, self.device)
                self.policy.critic.update_popart(all_rets, agent_id=ag)

            for _ in range(self.train_cfg.ppo_epochs):
                epoch_kl_sum = 0.0
                epoch_mb_cnt = 0
                for (
                    obs_b,
                    state_b,
                    mask_b,
                    act_b,
                    old_logp_b,
                    _,
                    ret_b,
                    adv_b,
                ) in self.buffer.get_batches(
                    ag,
                    num_mini_batches=self.train_cfg.num_mini_batches,
                    normalize_advantage=self.train_cfg.normalize_advantage,
                    device=self.device,
                ):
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

        self.buffer.clear()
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

    def save_checkpoint(
        self,
        path: Union[str, Path],
        episode: int,
        progress: float,
        best_eval_tpc: float = float("inf"),
        update_iter: int = 0,
        **extra_meta: Any,
    ) -> None:
        """保存完整检查点（网络、PopArt、优化器与 RNG 状态）。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.policy.state_dict()

        popart_stats: Dict[str, Any] = {
            "use_popart": bool(self.policy.critic.use_popart)
        }
        if self.policy.critic.use_popart and hasattr(self.policy.critic, "v_out"):
            v_out = self.policy.critic.v_out
            popart_stats.update(
                {
                    "mu": v_out.mu.detach().cpu().clone(),
                    "nu": v_out.nu.detach().cpu().clone(),
                    "sigma": v_out.sigma.detach().cpu().clone(),
                    "debiasing_term": v_out.debiasing_term.detach().cpu().clone(),
                }
            )

        rng_state: Dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        }
        now_dt = datetime.now()
        payload.update(
            {
                "popart_stats": popart_stats,
                "optimizers": {
                    "actors": {
                        ag: opt.state_dict()
                        for ag, opt in self.actor_optimizers.items()
                    },
                    "critic": self.critic_optimizer.state_dict(),
                },
                "rng": rng_state,
                "update_iter": int(update_iter),
                "episode": int(episode),
                "progress": float(progress),
                "best_eval_tpc": float(best_eval_tpc),
                "saved_at": now_dt.isoformat(timespec="seconds"),
                "algo_name": extra_meta.get("algo_name") or self.train_cfg.algo_name,
                "scenario_name": extra_meta.get("scenario_name")
                or self.train_cfg.scenario_name,
                "run_timestamp": extra_meta.get("run_timestamp")
                or now_dt.strftime("%Y%m%d_%H%M%S"),
                "seed": int(
                    extra_meta.get("seed")
                    if extra_meta.get("seed") is not None
                    else self.train_cfg.seed
                ),
            }
        )
        torch.save(payload, target)

    def load_checkpoint(
        self,
        path: Union[str, Path],
        restore_rng: bool = True,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """从检查点恢复策略、PopArt、优化器与可选 RNG 状态。"""
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.policy.load_state_dict(payload, strict=strict)

        popart_stats = payload.get("popart_stats")
        if (
            isinstance(popart_stats, dict)
            and popart_stats.get("use_popart")
            and self.policy.critic.use_popart
            and hasattr(self.policy.critic, "v_out")
        ):
            v_out = self.policy.critic.v_out
            for buf_name in ("mu", "nu", "sigma", "debiasing_term"):
                if buf_name in popart_stats and hasattr(v_out, buf_name):
                    getattr(v_out, buf_name).data.copy_(
                        popart_stats[buf_name].to(self.device)
                    )

        optimizers_payload = payload.get("optimizers")
        if isinstance(optimizers_payload, dict):
            actor_opts = optimizers_payload.get("actors", {})
            for ag in AGENTS:
                if ag in actor_opts:
                    self.actor_optimizers[ag].load_state_dict(actor_opts[ag])
            if "critic" in optimizers_payload:
                self.critic_optimizer.load_state_dict(optimizers_payload["critic"])

        if restore_rng and isinstance(payload.get("rng"), dict):
            rng_state = payload["rng"]
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "numpy" in rng_state:
                np.random.set_state(rng_state["numpy"])
            if "torch_cpu" in rng_state and rng_state["torch_cpu"] is not None:
                torch.set_rng_state(rng_state["torch_cpu"].cpu())
            if (
                torch.cuda.is_available()
                and rng_state.get("torch_cuda") is not None
            ):
                cuda_states = [t.cpu() for t in rng_state["torch_cuda"]]
                torch.cuda.set_rng_state_all(cuda_states)

        return {
            "update_iter": int(payload.get("update_iter", 0)),
            "episode": int(payload.get("episode", 0)),
            "progress": float(payload.get("progress", 0.0)),
            "best_eval_tpc": float(payload.get("best_eval_tpc", float("inf"))),
            "algo_name": payload.get("algo_name", ""),
            "scenario_name": payload.get("scenario_name", ""),
            "seed": payload.get("seed", None),
        }


register_algo(
    name="mappo",
    trainer_cls=UnifiedMAPPOTrainer,
    policy_cls=UnifiedMAPPOPolicy,
    requires_joint_cache=False,
    paradigm="on_policy",
    description="Unified CTDE MAPPO trainer with dynamic obs_spec and ablation support.",
)
