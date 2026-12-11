"""
[FILE_MANIFEST]
Algorithm       : Discrete MASAC (Multi-Agent Soft Actor-Critic)
Role            : Phase 2B 异步离策略最大熵强基线（精确掩码分布 + 自适应目标熵 + Twin-Q PopArt）
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/omw_aec_env.py
  - algo/base_trainer.py, algo/off_policy_buffer.py, algo/registry.py
  - utils/runtime_guard.py, utils/logger.py, utils/plotter.py
  - models/pa_network.py, models/mlp_actor.py
Dedicated Files :
  - algo/masac_trainer.py
  - models/twin_q_nets.py
Outputs         :
  - results/masac*_{ts}/checkpoints/{latest.pt, best_tpc.pt}
  - results/masac*_{ts}/logs/{train_metrics.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

离散动作多智能体软演员-评论家（Discrete MASAC）：复用 PA Pointer Head 与 Twin-Q PopArt，支持精确掩码熵与自适应温度。
"""

import copy
from dataclasses import asdict
from datetime import datetime
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.base_policy import BasePolicy
from algo.async_buffer import AGENTS
from algo.base_trainer import BaseMARLTrainer, resolve_device
from algo.off_policy_buffer import OffPolicyAsyncBuffer
from algo.registry import register_algo
from config.env_config import EnvConfig
from config.train_config import TrainConfig
from models import build_actors, resolve_obs_spec
from models.twin_q_nets import TwinQCritic, build_twin_q_critics
from utils.runtime_guard import RuntimeGuard


def _masked_probs_and_log_probs(
    logits: torch.Tensor, mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算严格合法掩码下的动作概率、安全对数概率（非法位置置 0 防 0*(-inf)）与合法动作数。"""
    mask_bool = mask > 0
    masked_logits = logits.masked_fill(~mask_bool, -1e9)
    probs = F.softmax(masked_logits, dim=-1)
    probs = probs * mask_bool.float()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    safe_log_probs = torch.where(mask_bool, log_probs, torch.zeros_like(log_probs))
    legal_counts = mask_bool.float().sum(dim=-1).clamp(min=1.0)
    return probs, safe_log_probs, legal_counts


def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """执行 Polyak 软更新：theta_target <- (1 - tau) * theta_target + tau * theta_source。"""
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)
        for tb, sb in zip(target.buffers(), source.buffers()):
            tb.data.copy_(sb.data)


class MASACPolicy(BasePolicy):
    """Discrete MASAC 策略封装：三方异构 Actor + 三方集中式 Twin-Q Critic。"""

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
        self.critics: Dict[str, TwinQCritic] = {
            ag: net.to(self.device)
            for ag, net in build_twin_q_critics(
                train_cfg, env_cfg, obs_spec=self.obs_spec, use_global_state=True
            ).items()
        }

    @torch.no_grad()
    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> int:
        actor = self.actors[agent_id]
        actor.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(mask, dtype=torch.int8, device=self.device)
        dist = actor.get_dist(obs_t, mask_t)
        if deterministic:
            return int(torch.argmax(dist.logits, dim=-1).item())
        return int(dist.sample().item())

    def state_dict(self) -> Dict[str, Any]:
        return {
            "actors": {ag: net.state_dict() for ag, net in self.actors.items()},
            "critics": {ag: net.state_dict() for ag, net in self.critics.items()},
            "obs_spec": dict(self.obs_spec),
            "train_cfg": asdict(self.train_cfg),
            "env_cfg": asdict(self.env_cfg),
        }

    def load_state_dict(self, payload: Dict[str, Any], strict: bool = True) -> None:
        for ag in AGENTS:
            self.actors[ag].load_state_dict(payload["actors"][ag], strict=strict)
            self.critics[ag].load_state_dict(payload["critics"][ag], strict=strict)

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
    ) -> "MASACPolicy":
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


class DiscreteMASACTrainer(BaseMARLTrainer):
    """异步离散 MASAC 训练器：精确掩码期望 Actor、Twin-Q PopArt 与自适应温度 alpha。"""

    requires_joint_cache: bool = False

    def __init__(
        self,
        policy: MASACPolicy,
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
        self.policy: MASACPolicy = policy
        self.target_critics: Dict[str, TwinQCritic] = {
            ag: copy.deepcopy(net).to(self.device)
            for ag, net in policy.critics.items()
        }
        for net in self.target_critics.values():
            net.eval()

        init_log_alpha = math.log(max(1e-4, float(train_cfg.sac_alpha_init)))
        self.log_alphas: Dict[str, torch.Tensor] = {
            ag: torch.tensor(
                init_log_alpha,
                dtype=torch.float32,
                device=self.device,
                requires_grad=bool(train_cfg.sac_auto_entropy),
            )
            for ag in AGENTS
        }

        self.actor_optimizers: Dict[str, torch.optim.Adam] = {
            ag: torch.optim.Adam(net.parameters(), lr=train_cfg.lr_actor, eps=1e-5)
            for ag, net in policy.actors.items()
        }
        self.critic_optimizers: Dict[str, torch.optim.Adam] = {
            ag: torch.optim.Adam(net.parameters(), lr=train_cfg.lr_critic, eps=1e-5)
            for ag, net in policy.critics.items()
        }
        self.alpha_optimizers: Dict[str, torch.optim.Adam] = {
            ag: torch.optim.Adam([self.log_alphas[ag]], lr=train_cfg.lr_actor, eps=1e-5)
            for ag in AGENTS
        }

        self.replay_buffer = OffPolicyAsyncBuffer(
            obs_spec=self.obs_spec,
            capacity=int(train_cfg.buffer_capacity),
            store_joint_cache=False,
        )
        self._episodes_collected: int = 0

    def get_episodes_per_update(self) -> int:
        """离策略每采集 1 个完整回合后执行 off_policy_updates_per_episode 次梯度步。"""
        return 1

    def get_optimizers(self) -> List[torch.optim.Optimizer]:
        opts: List[torch.optim.Optimizer] = [
            self.actor_optimizers[ag] for ag in AGENTS
        ] + [self.critic_optimizers[ag] for ag in AGENTS]
        if self.train_cfg.sac_auto_entropy:
            opts.extend(self.alpha_optimizers[ag] for ag in AGENTS)
        return opts

    def get_named_modules(self) -> Dict[str, nn.Module]:
        mods: Dict[str, nn.Module] = {
            f"{ag}_actor": self.policy.actors[ag] for ag in AGENTS
        }
        for ag in AGENTS:
            mods[f"{ag}_critic"] = self.policy.critics[ag]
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
        """采集完整回合异步转移写入环形经验池（预热期在合法掩码内均匀随机探索）。"""
        tpcs: List[float] = []
        makespans: List[float] = []
        completions: List[float] = []
        valid_steps: List[float] = []
        ep_returns: List[float] = []
        act_counts: Dict[str, int] = {ag: 0 for ag in AGENTS}
        wait_counts: Dict[str, int] = {ag: 0 for ag in AGENTS}
        last_alpha = 0.0
        last_soft_mask_on = False

        base_env = getattr(env, "unwrapped", env)
        warmup_eps = int(self.train_cfg.off_policy_warmup_episodes)

        for ep_offset in range(num_episodes):
            ep_idx = start_episode + ep_offset
            progress = min(1.0, float(ep_idx) / float(max(1, total_episodes)))
            ep_seed = base_seed + ep_idx
            in_warmup = self._episodes_collected < warmup_eps

            self.replay_buffer.reset_episode_state()
            ag, obs, mask, info = env.reset_async(seed=ep_seed, progress=progress)
            last_alpha = float(base_env.alpha)
            last_soft_mask_on = bool(base_env.soft_mask_on)
            ep_return = 0.0

            while ag is not None:
                assert obs is not None and mask is not None
                state = env.global_state(append_agent_id=False)
                if in_warmup:
                    legal = np.flatnonzero(mask > 0)
                    act = int(np.random.choice(legal))
                else:
                    act = self.policy.select_action(ag, obs, mask, deterministic=False)

                act_counts[ag] += 1
                if act == 0:
                    wait_counts[ag] += 1
                self.replay_buffer.record_action(ag, obs, state, mask, act)

                next_ag, transitions, info = env.step_async(ag, act)
                next_state = env.global_state(append_agent_id=False)
                for t_ag, (rew, n_obs, n_mask, terminated, truncated) in transitions.items():
                    ep_return += float(rew)
                    self.replay_buffer.close_transition(
                        agent_id=t_ag,
                        reward=float(rew),
                        next_obs=n_obs,
                        next_state=next_state,
                        next_mask=n_mask,
                        terminated=bool(terminated),
                        truncated=bool(truncated),
                    )

                ag = next_ag
                if ag is not None:
                    obs = info["next_obs"]
                    mask = info["next_mask"]

            self.replay_buffer.reset_episode_state()
            self._episodes_collected += 1
            terminated = bool(info["terminated"])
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
        """执行 off_policy_updates_per_episode 次离散 MASAC 梯度更新与软目标同步。"""
        guard = runtime_guard if runtime_guard is not None else RuntimeGuard()
        named_mods = self.get_named_modules()
        batch_size = int(self.train_cfg.batch_size)
        n_grad_steps = max(1, int(self.train_cfg.off_policy_updates_per_episode))
        grad_scale = float(self.current_scale_grad_factor)
        gamma = float(self.train_cfg.gamma)
        tau = float(self.train_cfg.tau)
        ent_scale = float(self.train_cfg.sac_target_entropy_scale)

        if self._episodes_collected < int(self.train_cfg.off_policy_warmup_episodes):
            self.last_health_error = ""
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "critic_loss": 0.0,
                "pa_actor_loss": 0.0,
                "ta_actor_loss": 0.0,
                "aa_actor_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "health_ok": 1.0,
            }

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        n_updates = 0
        agent_actor_loss: Dict[str, float] = {ag: 0.0 for ag in AGENTS}
        agent_updates: Dict[str, int] = {ag: 0 for ag in AGENTS}
        health_ok = True
        health_error = ""

        for _ in range(n_grad_steps):
            if not health_ok:
                break
            for ag in AGENTS:
                if not health_ok or not self.replay_buffer.can_sample(ag, batch_size):
                    continue

                batch = self.replay_buffer.sample(ag, batch_size, device=self.device)
                obs_b = batch["obs"]
                state_b = batch["state"]
                mask_b = batch["mask"]
                act_b = batch["action"]
                rew_b = batch["reward"]
                n_obs_b = batch["next_obs"]
                n_state_b = batch["next_state"]
                n_mask_b = batch["next_mask"]
                done_mask_b = batch["done_mask"]

                actor = self.policy.actors[ag]
                critic = self.policy.critics[ag]
                target_critic = self.target_critics[ag]
                actor.train()
                critic.train()

                alpha_val = float(
                    torch.exp(self.log_alphas[ag].detach().clamp(-5.0, 2.0)).item()
                )

                # 1. 计算物理尺度离散软贝尔曼目标并更新 Critic（含可选 PopArt）
                with torch.no_grad():
                    n_logits = actor(n_obs_b, n_mask_b)
                    n_probs, n_logp, _ = _masked_probs_and_log_probs(n_logits, n_mask_b)
                    q1_t, q2_t = target_critic.get_q_values(n_obs_b, n_state_b)
                    min_q_t = torch.minimum(q1_t, q2_t)
                    next_v = (n_probs * (min_q_t - alpha_val * n_logp)).sum(dim=-1)
                    td_target_phys = rew_b + gamma * done_mask_b * next_v

                if critic.use_popart:
                    critic.update_popart(td_target_phys)
                td_target_norm = critic.normalize_target(td_target_phys)

                q1_all, q2_all = critic(obs_b, state_b)
                q1_pred = q1_all.gather(1, act_b.unsqueeze(-1)).squeeze(-1)
                q2_pred = q2_all.gather(1, act_b.unsqueeze(-1)).squeeze(-1)
                critic_loss = 0.5 * (
                    F.mse_loss(q1_pred, td_target_norm)
                    + F.mse_loss(q2_pred, td_target_norm)
                )

                self.critic_optimizers[ag].zero_grad()
                (grad_scale * critic_loss).backward()
                critic_gn = float(
                    nn.utils.clip_grad_norm_(
                        critic.parameters(), self.train_cfg.max_grad_norm
                    ).item()
                )

                # 2. 精确离散期望策略梯度更新 Actor
                logits = actor(obs_b, mask_b)
                probs, logp, legal_cnt = _masked_probs_and_log_probs(logits, mask_b)
                with torch.no_grad():
                    q1_phys, q2_phys = critic.get_q_values(obs_b, state_b)
                    min_q_phys = torch.minimum(q1_phys, q2_phys)
                actor_loss = (probs * (alpha_val * logp - min_q_phys)).sum(dim=-1).mean()
                entropy_vec = -(probs * logp).sum(dim=-1)
                entropy_val = float(entropy_vec.mean().item())

                self.actor_optimizers[ag].zero_grad()
                (grad_scale * actor_loss).backward()
                actor_gn = float(
                    nn.utils.clip_grad_norm_(
                        actor.parameters(), self.train_cfg.max_grad_norm
                    ).item()
                )

                ok, err_msg = guard.check_health(
                    losses={
                        "actor_loss": float(actor_loss.item()),
                        "critic_loss": float(critic_loss.item()),
                        "entropy": entropy_val,
                    },
                    grad_norms={f"{ag}_actor": actor_gn, f"{ag}_critic": critic_gn},
                    critic_outputs=[q1_pred, q2_pred],
                    named_modules=named_mods,
                )
                if not ok:
                    self.critic_optimizers[ag].zero_grad()
                    self.actor_optimizers[ag].zero_grad()
                    health_ok = False
                    health_error = err_msg
                    break

                self.critic_optimizers[ag].step()
                self.actor_optimizers[ag].step()

                # 3. 按当前合法动作数自适应调节温度 alpha
                if self.train_cfg.sac_auto_entropy:
                    target_ent = ent_scale * torch.log(legal_cnt)
                    alpha_loss = (
                        self.log_alphas[ag] * (entropy_vec.detach() - target_ent)
                    ).mean()
                    self.alpha_optimizers[ag].zero_grad()
                    alpha_loss.backward()
                    self.alpha_optimizers[ag].step()
                    with torch.no_grad():
                        self.log_alphas[ag].clamp_(-5.0, 2.0)

                _soft_update(target_critic, critic, tau)

                total_actor_loss += float(actor_loss.item())
                total_critic_loss += float(critic_loss.item())
                total_entropy += entropy_val
                n_updates += 1
                agent_actor_loss[ag] += float(actor_loss.item())
                agent_updates[ag] += 1

        self.last_health_error = health_error
        denom = max(1, n_updates)
        return {
            "policy_loss": total_actor_loss / denom,
            "value_loss": total_critic_loss / denom,
            "critic_loss": total_critic_loss / denom,
            "pa_actor_loss": agent_actor_loss["PA"] / max(1, agent_updates["PA"]),
            "ta_actor_loss": agent_actor_loss["TA"] / max(1, agent_updates["TA"]),
            "aa_actor_loss": agent_actor_loss["AA"] / max(1, agent_updates["AA"]),
            "entropy": total_entropy / denom,
            "approx_kl": 0.0,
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
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.policy.state_dict()
        now_dt = datetime.now()
        payload.update(
            {
                "target_critics": {
                    ag: net.state_dict() for ag, net in self.target_critics.items()
                },
                "log_alphas": {
                    ag: float(t.detach().item()) for ag, t in self.log_alphas.items()
                },
                "optimizers": {
                    "actors": {
                        ag: opt.state_dict()
                        for ag, opt in self.actor_optimizers.items()
                    },
                    "critics": {
                        ag: opt.state_dict()
                        for ag, opt in self.critic_optimizers.items()
                    },
                    "alphas": {
                        ag: opt.state_dict()
                        for ag, opt in self.alpha_optimizers.items()
                    },
                },
                "rng": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch_cpu": torch.get_rng_state(),
                    "torch_cuda": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    ),
                },
                "episodes_collected": int(self._episodes_collected),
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
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.policy.load_state_dict(payload, strict=strict)

        if "target_critics" in payload:
            for ag in AGENTS:
                self.target_critics[ag].load_state_dict(
                    payload["target_critics"][ag], strict=strict
                )
        else:
            for ag in AGENTS:
                self.target_critics[ag].load_state_dict(
                    self.policy.critics[ag].state_dict()
                )

        if "log_alphas" in payload:
            for ag in AGENTS:
                if ag in payload["log_alphas"]:
                    self.log_alphas[ag].data.fill_(float(payload["log_alphas"][ag]))

        opts = payload.get("optimizers")
        if isinstance(opts, dict):
            for ag in AGENTS:
                if ag in opts.get("actors", {}):
                    self.actor_optimizers[ag].load_state_dict(opts["actors"][ag])
                if ag in opts.get("critics", {}):
                    self.critic_optimizers[ag].load_state_dict(opts["critics"][ag])
                if ag in opts.get("alphas", {}):
                    self.alpha_optimizers[ag].load_state_dict(opts["alphas"][ag])

        self._episodes_collected = int(
            payload.get("episodes_collected", payload.get("episode", 0))
        )

        if restore_rng and isinstance(payload.get("rng"), dict):
            rng_state = payload["rng"]
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "numpy" in rng_state:
                np.random.set_state(rng_state["numpy"])
            if "torch_cpu" in rng_state and rng_state["torch_cpu"] is not None:
                torch.set_rng_state(rng_state["torch_cpu"].cpu())
            if torch.cuda.is_available() and rng_state.get("torch_cuda") is not None:
                torch.cuda.set_rng_state_all([t.cpu() for t in rng_state["torch_cuda"]])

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
    name="masac",
    trainer_cls=DiscreteMASACTrainer,
    policy_cls=MASACPolicy,
    requires_joint_cache=False,
    paradigm="off_policy",
    description="Discrete MASAC with exact masked policy expectation, adaptive entropy, and Twin-Q PopArt.",
)
