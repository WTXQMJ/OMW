"""
[FILE_MANIFEST]
Algorithm       : R-Base (Residual-GRU Memory-Augmented Stochastic MARL)
Role            : Phase 3 风险敏感递进对照第 2 档（残差 GRU + gru_chunk_len=64 截断分块 BPTT）
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/stochastic_engine.py, env_wrappers/omw_aec_env.py
  - algo/base_trainer.py, algo/registry.py
  - utils/runtime_guard.py, utils/logger.py, utils/plotter.py
Dedicated Files :
  - algo/recurrent_trainer.py
  - models/recurrent_nets.py
Outputs         :
  - results/r_base*_{ts}/checkpoints/{latest.pt, best_tpc.pt}
  - results/r_base*_{ts}/logs/{train_metrics.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

残差 GRU 记忆增强训练器（R-Base）：支持回合级隐态清零、gru_chunk_len=64 截断分块 BPTT 与安全列扩展热启动。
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
from algo.async_buffer import AGENTS
from algo.base_trainer import BaseMARLTrainer, resolve_device
from algo.registry import register_algo
from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig
from config.train_config import TrainConfig
from env_wrappers.omw_aec_env import OMWAECEnv
from env_wrappers.stochastic_engine import make_omw_env
from models import resolve_obs_spec
from models.recurrent_nets import (
    RecurrentCentralizedCritic,
    build_recurrent_actors,
    build_recurrent_critic,
    safe_load_with_column_expansion,
)
from utils.runtime_guard import RuntimeGuard


class RecurrentPolicy(BasePolicy):
    """残差 GRU 记忆增强策略封装：维护回合内隐态，reset_episode() 强制清零。"""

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
            for ag, net in build_recurrent_actors(
                train_cfg, env_cfg, obs_spec=self.obs_spec
            ).items()
        }
        self.critic: RecurrentCentralizedCritic = build_recurrent_critic(
            train_cfg, env_cfg, obs_spec=self.obs_spec
        ).to(self.device)

        self._actor_h: Dict[str, Optional[torch.Tensor]] = {ag: None for ag in AGENTS}
        self._critic_h: Dict[str, Optional[torch.Tensor]] = {ag: None for ag in AGENTS}
        self.reset_episode()

    def reset_episode(self) -> None:
        """回合开始/结束时强制将三方 Actor 与 Critic 隐状态清零。"""
        for ag in AGENTS:
            self._actor_h[ag] = self.actors[ag].init_hidden(1, self.device)  # type: ignore[operator]
            self._critic_h[ag] = self.critic.init_hidden(1, self.device)

    @torch.no_grad()
    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> int:
        """推进对应智能体隐态并返回合法离散动作。"""
        actor = self.actors[agent_id]
        actor.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(mask, dtype=torch.int8, device=self.device)
        logits, h_next = actor.forward_seq(obs_t, mask_t, self._actor_h[agent_id])  # type: ignore[operator]
        self._actor_h[agent_id] = h_next.detach()
        if deterministic:
            return int(torch.argmax(logits, dim=-1).item())
        dist = torch.distributions.Categorical(logits=logits)
        return int(dist.sample().item())

    @torch.no_grad()
    def act_with_value(
        self,
        agent_id: str,
        obs: np.ndarray,
        state: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, float, float, np.ndarray, np.ndarray]:
        """采样动作并返回 (act, logp, val_phys, actor_h_in_np, critic_h_in_np)。"""
        actor = self.actors[agent_id]
        actor.eval()
        self.critic.eval()

        h_a_in = self._actor_h[agent_id]
        h_c_in = self._critic_h[agent_id]
        assert h_a_in is not None and h_c_in is not None

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(mask, dtype=torch.int8, device=self.device)

        logits, h_a_next = actor.forward_seq(obs_t, mask_t, h_a_in)  # type: ignore[operator]
        dist = torch.distributions.Categorical(logits=logits)
        act_t = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = float(dist.log_prob(act_t).item())

        val_t, h_c_next = self.critic.get_value(state_t, agent_id=agent_id, h=h_c_in)
        self._actor_h[agent_id] = h_a_next.detach()
        self._critic_h[agent_id] = h_c_next.detach()

        return (
            int(act_t.item()),
            log_prob,
            float(val_t.item()),
            h_a_in.squeeze(0).squeeze(0).detach().cpu().numpy(),
            h_c_in.squeeze(0).squeeze(0).detach().cpu().numpy(),
        )

    @torch.no_grad()
    def get_value(self, state: np.ndarray, agent_id: str) -> float:
        self.critic.eval()
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        val_t, _ = self.critic.get_value(
            state_t, agent_id=agent_id, h=self._critic_h[agent_id]
        )
        return float(val_t.item())

    def load_pretrained_with_expansion(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """从 Phase 2 前馈检查点安全列扩展热启动至残差 GRU 结构（残差门初始 0.0）。"""
        report: Dict[str, Any] = {}
        src_actors = payload.get("actors", {})
        for ag in AGENTS:
            if ag in src_actors:
                report[f"{ag}_actor"] = safe_load_with_column_expansion(
                    self.actors[ag], src_actors[ag], layout_mode="append"
                )
        if "critic" in payload:
            c_layout = (
                "insert_before_onehot"
                if self.train_cfg.critic_mode == "shared_onehot"
                else "append"
            )
            report["critic"] = safe_load_with_column_expansion(
                self.critic,
                payload["critic"],
                layout_mode=c_layout,
                onehot_tail_dim=3,
            )
        return report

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
    ) -> "RecurrentPolicy":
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


class RecurrentStochTrainer(BaseMARLTrainer):
    """残差 GRU 截断分块 BPTT 训练器（gru_chunk_len=64），支持随机扰动与热启动微调。"""

    requires_joint_cache: bool = False
    gru_chunk_len: int = 64

    def __init__(
        self,
        policy: RecurrentPolicy,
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
        self.policy: RecurrentPolicy = policy
        self.actor_optimizers: Dict[str, torch.optim.Adam] = {
            ag: torch.optim.Adam(net.parameters(), lr=train_cfg.lr_actor, eps=1e-5)
            for ag, net in policy.actors.items()
        }
        self.critic_optimizer = torch.optim.Adam(
            policy.critic.parameters(), lr=train_cfg.lr_critic, eps=1e-5
        )
        # 按完整回合存储序列切片，供 gru_chunk_len=64 截断分块 BPTT 与 CVaR 回合级加权使用
        self._rollout_episodes: List[Dict[str, Any]] = []

    def build_env(
        self,
        scenario: ScenarioConfig,
        env_cfg: EnvConfig,
        perturbation: Any = None,
    ) -> Any:
        raw_env = make_omw_env(
            scenario=scenario,
            cfg=env_cfg,
            perturbation=perturbation,
            enable_transit_obs_ext=bool(self.train_cfg.enable_transit_obs_ext),
        )
        return OMWAECEnv(base_env=raw_env, obs_mode=self.train_cfg.obs_mode)

    def load_pretrained(self, path: Union[str, Path]) -> Dict[str, Any]:
        self.train_cfg.finetune_mode = True
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        report = self.policy.load_pretrained_with_expansion(payload)
        return {
            "pretrained_from": str(path),
            "source_episode": int(payload.get("episode", 0)),
            "source_best_eval_tpc": float(payload.get("best_eval_tpc", float("inf"))),
            "expansion_report": report,
        }

    def get_optimizers(self) -> List[torch.optim.Optimizer]:
        return [self.actor_optimizers[ag] for ag in AGENTS] + [self.critic_optimizer]

    def get_named_modules(self) -> Dict[str, nn.Module]:
        mods: Dict[str, nn.Module] = {ag: self.policy.actors[ag] for ag in AGENTS}
        mods["critic"] = self.policy.critic
        return mods

    def _compute_episode_advantage_weights(
        self, episodes: List[Dict[str, Any]]
    ) -> List[float]:
        """返回本批各回合的优势加权因子（R-Base 风险中性恒为 1.0，CVaR 子类覆写）。"""
        return [1.0 for _ in episodes]

    def _terminal_reward_adjustment(
        self, ep_meta: Dict[str, Any]
    ) -> float:
        """训练期终局额外塑形项（R-Base 为 0.0，拉格朗日子类覆写以注入工期对偶罚项）。"""
        return 0.0

    def _post_update_hook(self, episodes: List[Dict[str, Any]]) -> Dict[str, float]:
        """每轮更新后的子类扩展钩子（拉格朗日子类用于更新对偶乘子 lambda）。"""
        return {}

    def collect_rollout(
        self,
        env: Any,
        num_episodes: int,
        start_episode: int,
        total_episodes: int,
        base_seed: int,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """采集完整回合序列并独立计算三轨 GAE（回合边界隐态清零，保留 truncated Bootstrap）。"""
        self._rollout_episodes = []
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
        base_env = getattr(env, "unwrapped", env)
        gamma = float(self.train_cfg.gamma)
        gae_lambda = float(self.train_cfg.gae_lambda)

        for ep_offset in range(num_episodes):
            ep_idx = start_episode + ep_offset
            progress = min(1.0, float(ep_idx) / float(max(1, total_episodes)))
            ep_seed = base_seed + ep_idx

            self.policy.reset_episode()
            ag, obs, mask, info = env.reset_async(seed=ep_seed, progress=progress)
            last_alpha = float(base_env.alpha)
            last_soft_mask_on = bool(base_env.soft_mask_on)
            ep_return = 0.0

            pending: Dict[str, Optional[Dict[str, Any]]] = {a: None for a in AGENTS}
            ep_trajs: Dict[str, List[Dict[str, Any]]] = {a: [] for a in AGENTS}

            while ag is not None:
                assert obs is not None and mask is not None
                state = env.global_state(append_agent_id=append_id)
                act, logp, val, ha_in, hc_in = self.policy.act_with_value(
                    ag, obs, state, mask, deterministic=False
                )
                act_counts[ag] += 1
                if act == 0:
                    wait_counts[ag] += 1
                pending[ag] = {
                    "obs": np.asarray(obs, dtype=np.float32).copy(),
                    "state": np.asarray(state, dtype=np.float32).copy(),
                    "mask": np.asarray(mask, dtype=np.int8).copy(),
                    "action": int(act),
                    "log_prob": float(logp),
                    "value": float(val),
                    "h_actor": ha_in,
                    "h_critic": hc_in,
                }

                next_ag, transitions, info = env.step_async(ag, act)
                for t_ag, (rew, _, _, terminated, _truncated) in transitions.items():
                    ep_return += float(rew)
                    step_rec = pending[t_ag]
                    if step_rec is not None:
                        step_rec["reward"] = float(rew)
                        step_rec["done"] = bool(terminated)
                        ep_trajs[t_ag].append(step_rec)
                        pending[t_ag] = None

                ag = next_ag
                if ag is not None:
                    obs = info["next_obs"]
                    mask = info["next_mask"]

            terminated = bool(info["terminated"])
            is_completed = terminated and not bool(info["is_max_time_fail"])
            makespan = float(info["t_now"])
            t_deadline = float(env.scenario.t_deadline)
            ep_meta: Dict[str, Any] = {
                "tpc": float(info["total_cost"]),
                "makespan": makespan,
                "t_deadline": t_deadline,
                "completed": is_completed,
                "on_time": is_completed and (makespan <= t_deadline + 1e-9),
            }
            term_adj = self._terminal_reward_adjustment(ep_meta)

            # 按三轨独立计算 GAE（仅 terminated 置 0；truncated 保留 Bootstrap）
            last_values: Dict[str, float] = {a: 0.0 for a in AGENTS}
            if not terminated:
                for b_ag in AGENTS:
                    s_end = base_env.obs_builder.build_global_state(
                        base_env.engine,
                        active_agent=b_ag,
                        entity_id=0,
                        append_agent_id=append_id,
                    )
                    last_values[b_ag] = self.policy.get_value(s_end, b_ag)

            packed_agents: Dict[str, Dict[str, np.ndarray]] = {}
            for a in AGENTS:
                if pending[a] is not None:
                    pending[a]["reward"] = 0.0  # type: ignore[index]
                    pending[a]["done"] = True  # type: ignore[index]
                    ep_trajs[a].append(pending[a])  # type: ignore[arg-type]
                    pending[a] = None
                traj = ep_trajs[a]
                n_s = len(traj)
                if n_s == 0:
                    continue
                if term_adj != 0.0:
                    traj[-1]["reward"] += term_adj

                val_arr = np.array([s["value"] for s in traj], dtype=np.float32)
                rew_arr = np.array([s["reward"] for s in traj], dtype=np.float32)
                done_arr = np.array([float(s["done"]) for s in traj], dtype=np.float32)
                adv_arr = np.zeros(n_s, dtype=np.float32)
                gae = 0.0
                for t in reversed(range(n_s)):
                    if t == n_s - 1:
                        non_term = 0.0 if terminated else 1.0
                        next_v = 0.0 if terminated else last_values[a]
                    else:
                        non_term = 1.0 - done_arr[t]
                        next_v = float(val_arr[t + 1])
                    delta = rew_arr[t] + gamma * next_v * non_term - val_arr[t]
                    gae = delta + gamma * gae_lambda * non_term * gae
                    adv_arr[t] = gae

                packed_agents[a] = {
                    "obs": np.stack([s["obs"] for s in traj], axis=0),
                    "state": np.stack([s["state"] for s in traj], axis=0),
                    "mask": np.stack([s["mask"] for s in traj], axis=0),
                    "action": np.array([s["action"] for s in traj], dtype=np.int64),
                    "log_prob": np.array([s["log_prob"] for s in traj], dtype=np.float32),
                    "return": adv_arr + val_arr,
                    "advantage": adv_arr,
                    "h_actor": np.stack([s["h_actor"] for s in traj], axis=0),
                    "h_critic": np.stack([s["h_critic"] for s in traj], axis=0),
                }

            ep_meta["agents"] = packed_agents
            self._rollout_episodes.append(ep_meta)
            tpcs.append(ep_meta["tpc"])
            makespans.append(makespan)
            completions.append(1.0 if is_completed else 0.0)
            valid_steps.append(float(info["valid_steps"]))
            ep_returns.append(ep_return)

        self.policy.reset_episode()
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
        """按 gru_chunk_len=64 切分截断 BPTT 序列块执行 PPO 更新与 RuntimeGuard 体检。"""
        guard = runtime_guard if runtime_guard is not None else RuntimeGuard()
        named_mods = self.get_named_modules()
        grad_scale = float(self.current_scale_grad_factor)
        ep_weights = self._compute_episode_advantage_weights(self._rollout_episodes)
        chunk_len = max(1, int(self.gru_chunk_len))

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
            if not health_ok:
                break

            # 按回合切分为长度 <= gru_chunk_len 的连续块，保留每块起始隐态 h_0
            chunks: List[Dict[str, Any]] = []
            all_adv_list: List[np.ndarray] = []
            all_ret_list: List[np.ndarray] = []
            for ep_rec, w_ep in zip(self._rollout_episodes, ep_weights):
                ag_data = ep_rec["agents"].get(ag)
                if ag_data is None:
                    continue
                n_s = int(ag_data["action"].shape[0])
                all_adv_list.append(ag_data["advantage"])
                all_ret_list.append(ag_data["return"])
                for s_idx in range(0, n_s, chunk_len):
                    e_idx = min(n_s, s_idx + chunk_len)
                    chunks.append(
                        {
                            "obs": ag_data["obs"][s_idx:e_idx],
                            "state": ag_data["state"][s_idx:e_idx],
                            "mask": ag_data["mask"][s_idx:e_idx],
                            "action": ag_data["action"][s_idx:e_idx],
                            "old_logp": ag_data["log_prob"][s_idx:e_idx],
                            "ret": ag_data["return"][s_idx:e_idx],
                            "adv": ag_data["advantage"][s_idx:e_idx],
                            "h_actor_0": ag_data["h_actor"][s_idx],
                            "h_critic_0": ag_data["h_critic"][s_idx],
                            "ep_weight": float(w_ep),
                        }
                    )

            if not chunks:
                continue

            all_adv = np.concatenate(all_adv_list, axis=0)
            adv_mean = float(np.mean(all_adv)) if len(all_adv) > 1 else 0.0
            adv_std = float(np.std(all_adv)) + 1e-8 if len(all_adv) > 1 else 1.0

            actor = self.policy.actors[ag]
            actor_opt = self.actor_optimizers[ag]
            actor.train()
            self.policy.critic.train()

            if self.policy.critic.use_popart:
                ret_t = torch.as_tensor(
                    np.concatenate(all_ret_list, axis=0),
                    dtype=torch.float32,
                    device=self.device,
                )
                self.policy.critic.update_popart(ret_t, agent_id=ag)

            for _ in range(self.train_cfg.ppo_epochs):
                random.shuffle(chunks)
                epoch_kl_sum = 0.0
                epoch_cnt = 0

                # 按 num_mini_batches 将序列块分批梯度累积后统一步进
                mb_groups = max(1, min(self.train_cfg.num_mini_batches, len(chunks)))
                group_size = max(1, (len(chunks) + mb_groups - 1) // mb_groups)

                for g_start in range(0, len(chunks), group_size):
                    sub_chunks = chunks[g_start : g_start + group_size]
                    if not sub_chunks:
                        continue

                    actor_opt.zero_grad()
                    self.critic_optimizer.zero_grad()

                    mb_p_loss_t = torch.tensor(0.0, device=self.device)
                    mb_v_loss_t = torch.tensor(0.0, device=self.device)
                    mb_ent_t = torch.tensor(0.0, device=self.device)
                    mb_kl_val = 0.0
                    critic_outs: List[torch.Tensor] = []

                    for ck in sub_chunks:
                        obs_c = torch.as_tensor(
                            ck["obs"], dtype=torch.float32, device=self.device
                        ).unsqueeze(0)
                        state_c = torch.as_tensor(
                            ck["state"], dtype=torch.float32, device=self.device
                        ).unsqueeze(0)
                        mask_c = torch.as_tensor(
                            ck["mask"], dtype=torch.int8, device=self.device
                        ).unsqueeze(0)
                        act_c = torch.as_tensor(
                            ck["action"], dtype=torch.long, device=self.device
                        )
                        old_lp_c = torch.as_tensor(
                            ck["old_logp"], dtype=torch.float32, device=self.device
                        )
                        ret_c = torch.as_tensor(
                            ck["ret"], dtype=torch.float32, device=self.device
                        )
                        adv_np = ck["adv"]
                        if self.train_cfg.normalize_advantage and len(all_adv) > 1:
                            adv_np = (adv_np - adv_mean) / adv_std
                        adv_c = (
                            torch.as_tensor(
                                adv_np, dtype=torch.float32, device=self.device
                            )
                            * ck["ep_weight"]
                        )
                        ha_0 = torch.as_tensor(
                            ck["h_actor_0"], dtype=torch.float32, device=self.device
                        ).view(1, 1, -1)
                        hc_0 = torch.as_tensor(
                            ck["h_critic_0"], dtype=torch.float32, device=self.device
                        ).view(1, 1, -1)

                        logits_c, _ = actor.forward_seq(obs_c, mask_c, ha_0)  # type: ignore[operator]
                        dist_c = torch.distributions.Categorical(
                            logits=logits_c.squeeze(0)
                        )
                        new_lp_c = dist_c.log_prob(act_c)
                        ent_c = dist_c.entropy().mean()

                        log_ratio = new_lp_c - old_lp_c
                        ratio = torch.exp(log_ratio)
                        surr1 = ratio * adv_c
                        surr2 = (
                            torch.clamp(
                                ratio,
                                1.0 - self.train_cfg.ppo_clip,
                                1.0 + self.train_cfg.ppo_clip,
                            )
                            * adv_c
                        )
                        p_loss_c = -torch.min(surr1, surr2).mean()

                        v_norm_c, _ = self.policy.critic.forward_seq(
                            state_c, agent_id=ag, h=hc_0
                        )
                        v_pred = v_norm_c.squeeze(0).squeeze(-1)
                        target_norm = self.policy.critic.normalize_target(
                            ret_c, agent_id=ag
                        )
                        if self.train_cfg.use_huber_loss:
                            v_loss_c = F.smooth_l1_loss(
                                v_pred, target_norm, beta=self.train_cfg.huber_delta
                            )
                        else:
                            v_loss_c = 0.5 * F.mse_loss(v_pred, target_norm)

                        mb_p_loss_t = mb_p_loss_t + p_loss_c
                        mb_v_loss_t = mb_v_loss_t + v_loss_c
                        mb_ent_t = mb_ent_t + ent_c
                        critic_outs.append(v_pred.detach())
                        with torch.no_grad():
                            mb_kl_val += float(((ratio - 1.0) - log_ratio).mean().item())

                    n_ck = float(len(sub_chunks))
                    policy_loss = mb_p_loss_t / n_ck
                    value_loss = mb_v_loss_t / n_ck
                    entropy = mb_ent_t / n_ck
                    approx_kl = mb_kl_val / n_ck

                    actor_loss = policy_loss - self.train_cfg.entropy_coef * entropy
                    (grad_scale * actor_loss).backward()
                    actor_gn = float(
                        nn.utils.clip_grad_norm_(
                            actor.parameters(), self.train_cfg.max_grad_norm
                        ).item()
                    )

                    (grad_scale * self.train_cfg.value_loss_coef * value_loss).backward()
                    critic_gn = float(
                        nn.utils.clip_grad_norm_(
                            self.policy.critic.parameters(),
                            self.train_cfg.max_grad_norm,
                        ).item()
                    )

                    ok, err_msg = guard.check_health(
                        losses={
                            "policy_loss": float(policy_loss.item()),
                            "value_loss": float(value_loss.item()),
                            "entropy": float(entropy.item()),
                            "approx_kl": approx_kl,
                        },
                        grad_norms={f"{ag}_actor": actor_gn, "critic": critic_gn},
                        critic_outputs=critic_outs,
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
                    epoch_cnt += 1

                if not health_ok:
                    break
                if (
                    self.train_cfg.target_kl > 0.0
                    and epoch_cnt > 0
                    and (epoch_kl_sum / epoch_cnt) > self.train_cfg.target_kl
                ):
                    kl_early_stops += 1
                    break

        hook_metrics = self._post_update_hook(self._rollout_episodes) if health_ok else {}
        self._rollout_episodes = []
        self.last_health_error = health_error
        denom = max(1, n_updates)
        res: Dict[str, float] = {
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
        res.update(hook_metrics)
        return res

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

        opts = payload.get("optimizers")
        if isinstance(opts, dict):
            for ag in AGENTS:
                if ag in opts.get("actors", {}):
                    self.actor_optimizers[ag].load_state_dict(opts["actors"][ag])
            if "critic" in opts:
                self.critic_optimizer.load_state_dict(opts["critic"])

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
    name="r_base",
    trainer_cls=RecurrentStochTrainer,
    policy_cls=RecurrentPolicy,
    requires_joint_cache=False,
    paradigm="risk_sensitive",
    description="Phase 3 Tier-2 Residual-GRU memory-augmented MARL with chunk_len=64 truncated BPTT.",
)
