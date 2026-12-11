"""
[FILE_MANIFEST]
Algorithm       : Async-QMIX (Monotonic Value Decomposition with Physical-Fact Replay)
Role            : Phase 2B 值分解流派强基线（单步活跃方反传 + 非活跃方实时目标前向 .detach() + 掩码 eps-greedy）
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/omw_aec_env.py, env_wrappers/joint_cache_wrapper.py
  - algo/base_trainer.py, algo/off_policy_buffer.py, algo/registry.py
  - utils/runtime_guard.py, utils/logger.py, utils/plotter.py
  - models/twin_q_nets.py (复用 PAPointerQNetwork / MaskedMLPQNetwork)
Dedicated Files :
  - algo/qmix_trainer.py
  - models/qmix_mixer.py
Outputs         :
  - results/qmix*_{ts}/checkpoints/{latest.pt, best_tpc.pt}
  - results/qmix*_{ts}/logs/{train_metrics.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

异步 QMIX 训练器：严禁缓存标量 Q 值，单步仅对活跃方个体 Q_i 与混合器反传梯度，非活跃方实时由目标网络前向并 detach。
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
from models import resolve_obs_spec
from models.qmix_mixer import QMIXMixer, build_qmix_mixer
from models.twin_q_nets import build_agent_q_net
from utils.runtime_guard import RuntimeGuard


def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """执行 Polyak 软更新。"""
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)
        for tb, sb in zip(target.buffers(), source.buffers()):
            tb.data.copy_(sb.data)


class QMIXPolicy(BasePolicy):
    """Async-QMIX 策略封装：分散执行仅依赖三方局部 Q 网络，训练期附带单调 QMIXMixer。"""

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

        # 分散执行个体 Q 网络严格仅接收局部观测（use_global_state=False），PA 复用 Pointer Head
        self.q_nets: Dict[str, nn.Module] = {
            ag: build_agent_q_net(
                ag,
                train_cfg,
                env_cfg,
                obs_spec=self.obs_spec,
                use_global_state=False,
            ).to(self.device)
            for ag in AGENTS
        }
        self.mixer: QMIXMixer = build_qmix_mixer(
            train_cfg, env_cfg, obs_spec=self.obs_spec
        ).to(self.device)

    @torch.no_grad()
    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
        epsilon: float = 0.0,
        **kwargs: Any,
    ) -> int:
        """在合法动作掩码内按 argmax（或训练期 epsilon-greedy）选择离散动作。"""
        legal = np.flatnonzero(mask > 0)
        if not deterministic and epsilon > 0.0 and random.random() < float(epsilon):
            return int(np.random.choice(legal))

        q_net = self.q_nets[agent_id]
        q_net.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(mask, dtype=torch.int8, device=self.device)
        q_vals = q_net(obs_t).masked_fill(mask_t == 0, -1e9)
        return int(torch.argmax(q_vals, dim=-1).item())

    def state_dict(self) -> Dict[str, Any]:
        return {
            "q_nets": {ag: net.state_dict() for ag, net in self.q_nets.items()},
            "mixer": self.mixer.state_dict(),
            "obs_spec": dict(self.obs_spec),
            "train_cfg": asdict(self.train_cfg),
            "env_cfg": asdict(self.env_cfg),
        }

    def load_state_dict(self, payload: Dict[str, Any], strict: bool = True) -> None:
        for ag in AGENTS:
            self.q_nets[ag].load_state_dict(payload["q_nets"][ag], strict=strict)
        self.mixer.load_state_dict(payload["mixer"], strict=strict)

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
    ) -> "QMIXPolicy":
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


class AsyncQMIXTrainer(BaseMARLTrainer):
    """异步 QMIX 训练器：基于物理事实池实时估值非活跃方并仅对活跃方 Q_i + Mixer 反传。"""

    requires_joint_cache: bool = True

    def __init__(
        self,
        policy: QMIXPolicy,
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
        self.policy: QMIXPolicy = policy
        self.target_q_nets: Dict[str, nn.Module] = {
            ag: copy.deepcopy(net).to(self.device)
            for ag, net in policy.q_nets.items()
        }
        for net in self.target_q_nets.values():
            net.eval()
        self.target_mixer: QMIXMixer = copy.deepcopy(policy.mixer).to(self.device)
        self.target_mixer.eval()

        # 为每个智能体配独立的 Q+Mixer 联合优化参数组或统一优化器（此处采用统一 Adam 确保单调混合器平滑）
        all_params = list(policy.mixer.parameters())
        for ag in AGENTS:
            all_params.extend(policy.q_nets[ag].parameters())
        self.optimizer = torch.optim.Adam(all_params, lr=train_cfg.lr_critic, eps=1e-5)

        self.replay_buffer = OffPolicyAsyncBuffer(
            obs_spec=self.obs_spec,
            capacity=int(train_cfg.buffer_capacity),
            store_joint_cache=True,
        )
        self._episodes_collected: int = 0

    def get_episodes_per_update(self) -> int:
        return 1

    def get_optimizers(self) -> List[torch.optim.Optimizer]:
        return [self.optimizer]

    def get_named_modules(self) -> Dict[str, nn.Module]:
        mods: Dict[str, nn.Module] = {
            f"{ag}_qnet": self.policy.q_nets[ag] for ag in AGENTS
        }
        mods["mixer"] = self.policy.mixer
        return mods

    def _compute_epsilon(self, progress: float) -> float:
        """按训练进度线性衰减掩码 epsilon-greedy 探索率。"""
        if self.train_cfg.finetune_mode:
            return float(self.train_cfg.qmix_eps_end)
        frac = max(1e-6, float(self.train_cfg.qmix_eps_anneal_frac))
        ratio = min(1.0, max(0.0, float(progress) / frac))
        return float(self.train_cfg.qmix_eps_start) + ratio * (
            float(self.train_cfg.qmix_eps_end) - float(self.train_cfg.qmix_eps_start)
        )

    def collect_rollout(
        self,
        env: Any,
        num_episodes: int,
        start_episode: int,
        total_episodes: int,
        base_seed: int,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """采集带物理事实 joint_cache 的完整回合轨迹（掩码 epsilon-greedy 探索）。"""
        tpcs: List[float] = []
        makespans: List[float] = []
        completions: List[float] = []
        valid_steps: List[float] = []
        ep_returns: List[float] = []
        act_counts: Dict[str, int] = {ag: 0 for ag in AGENTS}
        wait_counts: Dict[str, int] = {ag: 0 for ag in AGENTS}
        last_alpha = 0.0
        last_soft_mask_on = False
        last_eps = float(self.train_cfg.qmix_eps_start)

        base_env = getattr(env, "unwrapped", env)
        warmup_eps = int(self.train_cfg.off_policy_warmup_episodes)

        for ep_offset in range(num_episodes):
            ep_idx = start_episode + ep_offset
            progress = min(1.0, float(ep_idx) / float(max(1, total_episodes)))
            ep_seed = base_seed + ep_idx
            in_warmup = self._episodes_collected < warmup_eps
            eps = 1.0 if in_warmup else self._compute_epsilon(progress)
            last_eps = eps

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
                act = self.policy.select_action(
                    ag, obs, mask, deterministic=False, epsilon=eps
                )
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
            "epsilon": float(last_eps),
            "pa_wait_ratio": float(wait_counts["PA"] / max(1, act_counts["PA"])),
            "ta_hold_ratio": float(wait_counts["TA"] / max(1, act_counts["TA"])),
            "aa_idle_ratio": float(wait_counts["AA"] / max(1, act_counts["AA"])),
        }

    @torch.no_grad()
    def _eval_inactive_peer_q(
        self,
        peer_ag: str,
        peer_obs: torch.Tensor,
        peer_act_idx: torch.Tensor,
        peer_has_acted: torch.Tensor,
    ) -> torch.Tensor:
        """实时由目标网络前向计算非活跃方个体 Q 值并 .detach()（未行动方严格置 0.0）。"""
        safe_idx = peer_act_idx.clamp(min=0).unsqueeze(-1)
        q_all = self.target_q_nets[peer_ag](peer_obs)
        q_chosen = q_all.gather(1, safe_idx).squeeze(-1)
        return (q_chosen * peer_has_acted).detach()

    def update(
        self, runtime_guard: Optional[RuntimeGuard] = None
    ) -> Dict[str, float]:
        """执行异步 QMIX 更新：仅活跃方 Q_i 与 Mixer 反传梯度，非活跃方实时目标前向截断梯度。"""
        guard = runtime_guard if runtime_guard is not None else RuntimeGuard()
        named_mods = self.get_named_modules()
        batch_size = int(self.train_cfg.batch_size)
        n_grad_steps = max(1, int(self.train_cfg.off_policy_updates_per_episode))
        grad_scale = float(self.current_scale_grad_factor)
        gamma = float(self.train_cfg.gamma)
        tau = float(self.train_cfg.tau)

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

        total_td_loss = 0.0
        n_updates = 0
        agent_td_loss: Dict[str, float] = {ag: 0.0 for ag in AGENTS}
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
                act_b = batch["action"]
                rew_b = batch["reward"]
                n_obs_b = batch["next_obs"]
                n_state_b = batch["next_state"]
                n_mask_b = batch["next_mask"]
                done_mask_b = batch["done_mask"]

                self.policy.q_nets[ag].train()
                self.policy.mixer.train()

                # 1. 在线 Q_tot：仅当前活跃方 Q_i 保留梯度，非活跃两方由目标网络实时前向并 detach
                q_active_all = self.policy.q_nets[ag](obs_b)
                q_active = q_active_all.gather(1, act_b.unsqueeze(-1)).squeeze(-1)

                online_qs: List[torch.Tensor] = []
                for p_ag in AGENTS:
                    if p_ag == ag:
                        online_qs.append(q_active)
                    else:
                        online_qs.append(
                            self._eval_inactive_peer_q(
                                p_ag,
                                batch["joint_obs"][p_ag],
                                batch["joint_act_idx"][p_ag],
                                batch["joint_has_acted"][p_ag],
                            )
                        )
                agent_qs_online = torch.stack(online_qs, dim=-1)  # (B, 3)
                q_tot = self.policy.mixer(agent_qs_online, state_b).squeeze(-1)

                # 2. Double-Q 目标 Q_tot'：活跃方按严格合法掩码 argmax 选动作，truncated 保留 Bootstrap
                with torch.no_grad():
                    n_q_online = self.policy.q_nets[ag](n_obs_b).masked_fill(
                        n_mask_b == 0, -1e9
                    )
                    n_best_act = n_q_online.argmax(dim=-1, keepdim=True)
                    n_q_active = (
                        self.target_q_nets[ag](n_obs_b)
                        .gather(1, n_best_act)
                        .squeeze(-1)
                    )
                    next_qs: List[torch.Tensor] = []
                    for p_ag in AGENTS:
                        if p_ag == ag:
                            next_qs.append(n_q_active)
                        else:
                            next_qs.append(
                                self._eval_inactive_peer_q(
                                    p_ag,
                                    batch["next_joint_obs"][p_ag],
                                    batch["next_joint_act_idx"][p_ag],
                                    batch["next_joint_has_acted"][p_ag],
                                )
                            )
                    next_agent_qs = torch.stack(next_qs, dim=-1)  # (B, 3)
                    target_q_tot = self.target_mixer(next_agent_qs, n_state_b).squeeze(-1)
                    td_target = rew_b + gamma * done_mask_b * target_q_tot

                if self.train_cfg.use_huber_loss:
                    td_loss = F.smooth_l1_loss(
                        q_tot, td_target, beta=self.train_cfg.huber_delta
                    )
                else:
                    td_loss = 0.5 * F.mse_loss(q_tot, td_target)

                self.optimizer.zero_grad()
                (grad_scale * td_loss).backward()
                grad_norm = float(
                    nn.utils.clip_grad_norm_(
                        list(self.policy.q_nets[ag].parameters())
                        + list(self.policy.mixer.parameters()),
                        self.train_cfg.max_grad_norm,
                    ).item()
                )

                ok, err_msg = guard.check_health(
                    losses={"td_loss": float(td_loss.item())},
                    grad_norms={f"{ag}_qmix": grad_norm},
                    critic_outputs=[q_tot],
                    named_modules=named_mods,
                )
                if not ok:
                    self.optimizer.zero_grad()
                    health_ok = False
                    health_error = err_msg
                    break

                self.optimizer.step()
                _soft_update(self.target_q_nets[ag], self.policy.q_nets[ag], tau)
                _soft_update(self.target_mixer, self.policy.mixer, tau)

                total_td_loss += float(td_loss.item())
                n_updates += 1
                agent_td_loss[ag] += float(td_loss.item())
                agent_updates[ag] += 1

        self.last_health_error = health_error
        denom = max(1, n_updates)
        return {
            "policy_loss": total_td_loss / denom,
            "value_loss": total_td_loss / denom,
            "critic_loss": total_td_loss / denom,
            "pa_actor_loss": agent_td_loss["PA"] / max(1, agent_updates["PA"]),
            "ta_actor_loss": agent_td_loss["TA"] / max(1, agent_updates["TA"]),
            "aa_actor_loss": agent_td_loss["AA"] / max(1, agent_updates["AA"]),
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
                "target_q_nets": {
                    ag: net.state_dict() for ag, net in self.target_q_nets.items()
                },
                "target_mixer": self.target_mixer.state_dict(),
                "optimizer": self.optimizer.state_dict(),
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

        if "target_q_nets" in payload:
            for ag in AGENTS:
                self.target_q_nets[ag].load_state_dict(
                    payload["target_q_nets"][ag], strict=strict
                )
        else:
            for ag in AGENTS:
                self.target_q_nets[ag].load_state_dict(
                    self.policy.q_nets[ag].state_dict()
                )
        if "target_mixer" in payload:
            self.target_mixer.load_state_dict(payload["target_mixer"], strict=strict)
        else:
            self.target_mixer.load_state_dict(self.policy.mixer.state_dict())

        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])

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
    name="qmix",
    trainer_cls=AsyncQMIXTrainer,
    policy_cls=QMIXPolicy,
    requires_joint_cache=True,
    paradigm="off_policy",
    description="Async-QMIX with monotonic hypernetwork mixer, live target peer Qs, and masked eps-greedy.",
)
