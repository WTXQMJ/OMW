"""
[FILE_MANIFEST]
Algorithm       : Discrete MATD3 (Multi-Agent Twin Delayed DDPG with Masked ST Gumbel-Softmax)
Role            : Phase 2B 离策略确定性联合动作强基线（Straight-Through Gumbel-Softmax + Joint Twin-Q）
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/omw_aec_env.py, env_wrappers/joint_cache_wrapper.py
  - algo/base_trainer.py, algo/off_policy_buffer.py, algo/registry.py
  - utils/runtime_guard.py, utils/logger.py, utils/plotter.py
  - models/pa_network.py, models/mlp_actor.py
Dedicated Files :
  - algo/matd3_trainer.py
  - models/joint_twin_critic.py
Outputs         :
  - results/matd3*_{ts}/checkpoints/{latest.pt, best_tpc.pt}
  - results/matd3*_{ts}/logs/{train_metrics.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

离散动作 MATD3 训练器：基于 JointActionCacheWrapper 物理事实与合法掩码 Straight-Through Gumbel-Softmax 实现延迟策略更新。
"""

import copy
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Union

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
from models.joint_twin_critic import JointTwinCritic, build_joint_twin_critic
from utils.runtime_guard import RuntimeGuard


def _masked_st_gumbel_softmax(
    logits: torch.Tensor,
    mask: torch.Tensor,
    tau: float = 1.0,
    add_noise: bool = False,
) -> torch.Tensor:
    """合法掩码 Straight-Through Gumbel-Softmax：前向严格合法 One-Hot，反向可微回传梯度。"""
    mask_bool = mask > 0
    safe_logits = logits.masked_fill(~mask_bool, -1e9)
    if add_noise:
        u = torch.rand_like(safe_logits).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        gumbel = gumbel * mask_bool.float()
        perturbed = (safe_logits + gumbel) / max(1e-3, float(tau))
    else:
        perturbed = safe_logits / max(1e-3, float(tau))

    perturbed = perturbed.masked_fill(~mask_bool, -1e9)
    y_soft = F.softmax(perturbed, dim=-1) * mask_bool.float()
    y_soft = y_soft / y_soft.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    idx = y_soft.argmax(dim=-1, keepdim=True)
    y_hard = torch.zeros_like(y_soft).scatter_(-1, idx, 1.0)
    return (y_hard - y_soft).detach() + y_soft


def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)
        for tb, sb in zip(target.buffers(), source.buffers()):
            tb.data.copy_(sb.data)


class MATD3Policy(BasePolicy):
    """Discrete MATD3 策略封装：三方异构 Actor + 集中式 JointTwinCritic。"""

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
        self.critic: JointTwinCritic = build_joint_twin_critic(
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
        actor = self.actors[agent_id]
        actor.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.int8, device=self.device).unsqueeze(0)
        logits = actor(obs_t, mask_t)
        if deterministic:
            return int(torch.argmax(logits, dim=-1).item())
        oh = _masked_st_gumbel_softmax(
            logits, mask_t, tau=self.train_cfg.td3_gumbel_tau, add_noise=True
        )
        return int(torch.argmax(oh, dim=-1).item())

    def state_dict(self) -> Dict[str, Any]:
        return {
            "actors": {ag: net.state_dict() for ag, net in self.actors.items()},
            "critic": self.critic.state_dict(),
            "obs_spec": dict(self.obs_spec),
            "train_cfg": asdict(self.train_cfg),
            "env_cfg": asdict(self.env_cfg),
        }

    def load_state_dict(self, payload: Dict[str, Any], strict: bool = True) -> None:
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
    ) -> "MATD3Policy":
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


class DiscreteMATD3Trainer(BaseMARLTrainer):
    """离散 MATD3 训练器：依赖 JointActionCacheWrapper，支持 ST Gumbel-Softmax 与 policy_delay=2。"""

    requires_joint_cache: bool = True

    def __init__(
        self,
        policy: MATD3Policy,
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
        self.policy: MATD3Policy = policy
        self.target_actors: Dict[str, nn.Module] = {
            ag: copy.deepcopy(net).to(self.device)
            for ag, net in policy.actors.items()
        }
        for net in self.target_actors.values():
            net.eval()
        self.target_critic: JointTwinCritic = copy.deepcopy(policy.critic).to(
            self.device
        )
        self.target_critic.eval()

        self.actor_optimizers: Dict[str, torch.optim.Adam] = {
            ag: torch.optim.Adam(net.parameters(), lr=train_cfg.lr_actor, eps=1e-5)
            for ag, net in policy.actors.items()
        }
        self.critic_optimizer = torch.optim.Adam(
            policy.critic.parameters(), lr=train_cfg.lr_critic, eps=1e-5
        )
        self.replay_buffer = OffPolicyAsyncBuffer(
            obs_spec=self.obs_spec,
            capacity=int(train_cfg.buffer_capacity),
            store_joint_cache=True,
        )
        self._episodes_collected: int = 0
        self._critic_step_count: int = 0

    def get_episodes_per_update(self) -> int:
        return 1

    def get_optimizers(self) -> List[torch.optim.Optimizer]:
        return [self.actor_optimizers[ag] for ag in AGENTS] + [self.critic_optimizer]

    def get_named_modules(self) -> Dict[str, nn.Module]:
        mods: Dict[str, nn.Module] = {
            f"{ag}_actor": self.policy.actors[ag] for ag in AGENTS
        }
        mods["joint_critic"] = self.policy.critic
        return mods

    def _assemble_joint_action(
        self,
        active_ag: str,
        active_onehot: torch.Tensor,
        peer_onehots: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """按固定顺序 (PA, TA, AA) 拼接当前活跃方动作与另两方缓存动作 One-Hot。"""
        parts = [
            active_onehot if ag == active_ag else peer_onehots[ag] for ag in AGENTS
        ]
        return torch.cat(parts, dim=-1)

    def collect_rollout(
        self,
        env: Any,
        num_episodes: int,
        start_episode: int,
        total_episodes: int,
        base_seed: int,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """采集带 joint_cache 物理事实快照的异步转移写入环形经验池。"""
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
                pre_cache = (
                    env.get_joint_cache(active_agent=ag)
                    if hasattr(env, "get_joint_cache")
                    else info.get("joint_cache")
                )
                if in_warmup:
                    legal = np.flatnonzero(mask > 0)
                    act = int(np.random.choice(legal))
                else:
                    act = self.policy.select_action(ag, obs, mask, deterministic=False)

                act_counts[ag] += 1
                if act == 0:
                    wait_counts[ag] += 1
                self.replay_buffer.record_action(
                    ag, obs, state, mask, act, joint_cache=pre_cache
                )

                next_ag, transitions, info = env.step_async(ag, act)
                next_state = env.global_state(append_agent_id=False)
                post_cache = info.get("joint_cache")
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
                        next_joint_cache=post_cache,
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
        """执行 MATD3 联合 Twin-Q 更新与 policy_delay=2 延迟 ST Gumbel-Softmax 策略更新。"""
        guard = runtime_guard if runtime_guard is not None else RuntimeGuard()
        named_mods = self.get_named_modules()
        batch_size = int(self.train_cfg.batch_size)
        n_grad_steps = max(1, int(self.train_cfg.off_policy_updates_per_episode))
        grad_scale = float(self.current_scale_grad_factor)
        gamma = float(self.train_cfg.gamma)
        tau = float(self.train_cfg.tau)
        gumbel_tau = float(self.train_cfg.td3_gumbel_tau)
        policy_delay = max(1, int(self.train_cfg.td3_policy_delay))
        act_dims = self.obs_spec["act_dims"]  # type: ignore[index]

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
        n_critic_updates = 0
        n_actor_updates = 0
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

                self.policy.critic.train()
                act_oh = F.one_hot(act_b, num_classes=int(act_dims[ag])).float()
                joint_act = self._assemble_joint_action(
                    ag, act_oh, batch["joint_act_onehot"]
                )

                # 1. 目标平滑采样（带噪 ST Gumbel-Softmax）计算联合 Twin-Q TD 目标
                with torch.no_grad():
                    n_logits = self.target_actors[ag](n_obs_b, n_mask_b)
                    n_act_oh = _masked_st_gumbel_softmax(
                        n_logits, n_mask_b, tau=gumbel_tau, add_noise=True
                    )
                    n_joint_act = self._assemble_joint_action(
                        ag, n_act_oh, batch["next_joint_act_onehot"]
                    )
                    q1_t, q2_t = self.target_critic.get_q_values(n_state_b, n_joint_act)
                    min_q_t = torch.minimum(q1_t, q2_t).squeeze(-1)
                    td_target_phys = (rew_b + gamma * done_mask_b * min_q_t).unsqueeze(-1)

                if self.policy.critic.use_popart:
                    self.policy.critic.update_popart(td_target_phys)
                t1_norm, t2_norm = self.policy.critic.normalize_target(td_target_phys)

                q1_pred, q2_pred = self.policy.critic(state_b, joint_act)
                critic_loss = 0.5 * (
                    F.mse_loss(q1_pred, t1_norm) + F.mse_loss(q2_pred, t2_norm)
                )

                self.critic_optimizer.zero_grad()
                (grad_scale * critic_loss).backward()
                critic_gn = float(
                    nn.utils.clip_grad_norm_(
                        self.policy.critic.parameters(), self.train_cfg.max_grad_norm
                    ).item()
                )

                ok, err_msg = guard.check_health(
                    losses={"critic_loss": float(critic_loss.item())},
                    grad_norms={"joint_critic": critic_gn},
                    critic_outputs=[q1_pred, q2_pred],
                    named_modules=named_mods,
                )
                if not ok:
                    self.critic_optimizer.zero_grad()
                    health_ok = False
                    health_error = err_msg
                    break

                self.critic_optimizer.step()
                self._critic_step_count += 1
                total_critic_loss += float(critic_loss.item())
                n_critic_updates += 1

                # 2. 按 policy_delay=2 延迟更新 Actor 与软同步目标网络
                if self._critic_step_count % policy_delay == 0:
                    actor = self.policy.actors[ag]
                    actor.train()
                    logits = actor(obs_b, mask_b)
                    act_st = _masked_st_gumbel_softmax(
                        logits, mask_b, tau=gumbel_tau, add_noise=False
                    )
                    joint_act_pi = self._assemble_joint_action(
                        ag, act_st, batch["joint_act_onehot"]
                    )
                    actor_loss = -self.policy.critic.q1_forward(
                        state_b, joint_act_pi
                    ).mean()

                    self.actor_optimizers[ag].zero_grad()
                    (grad_scale * actor_loss).backward()
                    actor_gn = float(
                        nn.utils.clip_grad_norm_(
                            actor.parameters(), self.train_cfg.max_grad_norm
                        ).item()
                    )

                    ok_a, err_a = guard.check_health(
                        losses={"actor_loss": float(actor_loss.item())},
                        grad_norms={f"{ag}_actor": actor_gn},
                        named_modules=named_mods,
                    )
                    if not ok_a:
                        self.actor_optimizers[ag].zero_grad()
                        health_ok = False
                        health_error = err_a
                        break

                    self.actor_optimizers[ag].step()
                    _soft_update(self.target_actors[ag], actor, tau)
                    _soft_update(self.target_critic, self.policy.critic, tau)

                    total_actor_loss += float(actor_loss.item())
                    n_actor_updates += 1
                    agent_actor_loss[ag] += float(actor_loss.item())
                    agent_updates[ag] += 1

        self.last_health_error = health_error
        return {
            "policy_loss": total_actor_loss / max(1, n_actor_updates),
            "value_loss": total_critic_loss / max(1, n_critic_updates),
            "critic_loss": total_critic_loss / max(1, n_critic_updates),
            "pa_actor_loss": agent_actor_loss["PA"] / max(1, agent_updates["PA"]),
            "ta_actor_loss": agent_actor_loss["TA"] / max(1, agent_updates["TA"]),
            "aa_actor_loss": agent_actor_loss["AA"] / max(1, agent_updates["AA"]),
            "entropy": 0.0,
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
                "target_actors": {
                    ag: net.state_dict() for ag, net in self.target_actors.items()
                },
                "target_critic": self.target_critic.state_dict(),
                "optimizers": {
                    "actors": {
                        ag: opt.state_dict()
                        for ag, opt in self.actor_optimizers.items()
                    },
                    "critic": self.critic_optimizer.state_dict(),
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
                "critic_step_count": int(self._critic_step_count),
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

        if "target_actors" in payload:
            for ag in AGENTS:
                self.target_actors[ag].load_state_dict(
                    payload["target_actors"][ag], strict=strict
                )
        else:
            for ag in AGENTS:
                self.target_actors[ag].load_state_dict(
                    self.policy.actors[ag].state_dict()
                )
        if "target_critic" in payload:
            self.target_critic.load_state_dict(payload["target_critic"], strict=strict)
        else:
            self.target_critic.load_state_dict(self.policy.critic.state_dict())

        opts = payload.get("optimizers")
        if isinstance(opts, dict):
            for ag in AGENTS:
                if ag in opts.get("actors", {}):
                    self.actor_optimizers[ag].load_state_dict(opts["actors"][ag])
            if "critic" in opts:
                self.critic_optimizer.load_state_dict(opts["critic"])

        self._episodes_collected = int(
            payload.get("episodes_collected", payload.get("episode", 0))
        )
        self._critic_step_count = int(payload.get("critic_step_count", 0))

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
    name="matd3",
    trainer_cls=DiscreteMATD3Trainer,
    policy_cls=MATD3Policy,
    requires_joint_cache=True,
    paradigm="off_policy",
    description="Discrete MATD3 with JointTwinCritic, masked ST Gumbel-Softmax, and policy_delay=2.",
)
