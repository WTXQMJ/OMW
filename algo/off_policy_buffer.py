"""异步离策略环形经验回放池：存储 5 元组与三方物理事实 joint_cache，严禁存标量 Q 值，严格解耦 terminated 与 truncated。"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch

from algo.async_buffer import AGENTS


def _default_obs_spec() -> Dict[str, Any]:
    """返回默认 mode_b 维度规格，供无外部 obs_spec 传入时安全初始化。"""
    return {
        "obs_dims": {"PA": 27, "TA": 8, "AA": 8},
        "act_dims": {"PA": 6, "TA": 3, "AA": 4},
        "global_state_dim": 25,
    }


def _assert_no_scalar_q(cache: Optional[Dict[str, Any]]) -> None:
    """强制校验 joint_cache 仅包含物理事实，严禁混入任何标量 Q 值字段。"""
    if cache is None:
        return
    forbidden = {"q_value", "q_values", "q_tot", "target_q"}
    bad = forbidden.intersection(cache.keys())
    if bad:
        raise ValueError(
            f"[OffPolicyAsyncBuffer] 严禁在经验池缓存标量 Q 值字段: {sorted(bad)}"
        )


@dataclass
class _PendingStep:
    obs: np.ndarray
    state: np.ndarray
    mask: np.ndarray
    action: int
    joint_cache: Optional[Dict[str, Any]] = None


class _AgentRingBuffer:
    """单个智能体轨道的预分配 NumPy 环形缓冲区。"""

    def __init__(
        self,
        agent_id: str,
        capacity: int,
        obs_dims: Dict[str, int],
        act_dims: Dict[str, int],
        state_dim: int,
        store_joint_cache: bool = True,
    ) -> None:
        self.agent_id = agent_id
        self.capacity = max(1, int(capacity))
        self.obs_dim = int(obs_dims[agent_id])
        self.act_dim = int(act_dims[agent_id])
        self.state_dim = int(state_dim)
        self.store_joint_cache = bool(store_joint_cache)

        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.state = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.mask = np.zeros((self.capacity, self.act_dim), dtype=np.int8)
        self.action = np.zeros((self.capacity,), dtype=np.int64)
        self.reward = np.zeros((self.capacity,), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_state = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.next_mask = np.zeros((self.capacity, self.act_dim), dtype=np.int8)
        self.done_mask = np.zeros((self.capacity,), dtype=np.float32)
        self.terminated = np.zeros((self.capacity,), dtype=np.bool_)
        self.truncated = np.zeros((self.capacity,), dtype=np.bool_)

        # 三方上步物理事实快照（仅存观测、动作 One-Hot/索引与 has_acted，零标量 Q 值）
        self.joint_obs: Dict[str, np.ndarray] = {}
        self.joint_act_onehot: Dict[str, np.ndarray] = {}
        self.joint_act_idx: Dict[str, np.ndarray] = {}
        self.joint_has_acted: Dict[str, np.ndarray] = {}
        self.next_joint_obs: Dict[str, np.ndarray] = {}
        self.next_joint_act_onehot: Dict[str, np.ndarray] = {}
        self.next_joint_act_idx: Dict[str, np.ndarray] = {}
        self.next_joint_has_acted: Dict[str, np.ndarray] = {}

        if self.store_joint_cache:
            for ag in AGENTS:
                od = int(obs_dims[ag])
                ad = int(act_dims[ag])
                self.joint_obs[ag] = np.zeros((self.capacity, od), dtype=np.float32)
                self.joint_act_onehot[ag] = np.zeros(
                    (self.capacity, ad), dtype=np.float32
                )
                self.joint_act_idx[ag] = np.full(
                    (self.capacity,), -1, dtype=np.int64
                )
                self.joint_has_acted[ag] = np.zeros((self.capacity,), dtype=np.float32)

                self.next_joint_obs[ag] = np.zeros(
                    (self.capacity, od), dtype=np.float32
                )
                self.next_joint_act_onehot[ag] = np.zeros(
                    (self.capacity, ad), dtype=np.float32
                )
                self.next_joint_act_idx[ag] = np.full(
                    (self.capacity,), -1, dtype=np.int64
                )
                self.next_joint_has_acted[ag] = np.zeros(
                    (self.capacity,), dtype=np.float32
                )

        self._ptr: int = 0
        self._size: int = 0

    def push(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        mask: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_state: np.ndarray,
        next_mask: np.ndarray,
        terminated: bool,
        truncated: bool,
        joint_cache: Optional[Dict[str, Any]] = None,
        next_joint_cache: Optional[Dict[str, Any]] = None,
    ) -> None:
        """写入一条已闭合异步转移，done_mask 严格按 1.0 - float(terminated) 计算。"""
        _assert_no_scalar_q(joint_cache)
        _assert_no_scalar_q(next_joint_cache)

        idx = self._ptr
        self.obs[idx] = np.asarray(obs, dtype=np.float32)
        self.state[idx] = np.asarray(state, dtype=np.float32)
        self.mask[idx] = np.asarray(mask, dtype=np.int8)
        self.action[idx] = int(action)
        self.reward[idx] = float(reward)
        self.next_obs[idx] = np.asarray(next_obs, dtype=np.float32)
        self.next_state[idx] = np.asarray(next_state, dtype=np.float32)
        self.next_mask[idx] = np.asarray(next_mask, dtype=np.int8)
        # 核心铁律：仅 terminated=True 置 done_mask=0；truncated=True 保留 Bootstrap (done_mask=1)
        self.terminated[idx] = bool(terminated)
        self.truncated[idx] = bool(truncated)
        self.done_mask[idx] = 0.0 if bool(terminated) else 1.0

        if self.store_joint_cache:
            self._write_cache_slot(
                idx,
                joint_cache,
                self.joint_obs,
                self.joint_act_onehot,
                self.joint_act_idx,
                self.joint_has_acted,
            )
            self._write_cache_slot(
                idx,
                next_joint_cache,
                self.next_joint_obs,
                self.next_joint_act_onehot,
                self.next_joint_act_idx,
                self.next_joint_has_acted,
            )

        self._ptr = (self._ptr + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    @staticmethod
    def _write_cache_slot(
        idx: int,
        cache: Optional[Dict[str, Any]],
        obs_buf: Dict[str, np.ndarray],
        oh_buf: Dict[str, np.ndarray],
        act_buf: Dict[str, np.ndarray],
        acted_buf: Dict[str, np.ndarray],
    ) -> None:
        """将单个时刻的三方物理事实快照写入对应槽位（缺失时清零且 has_acted=0）。"""
        if cache is None:
            for ag in AGENTS:
                obs_buf[ag][idx].fill(0.0)
                oh_buf[ag][idx].fill(0.0)
                act_buf[ag][idx] = -1
                acted_buf[ag][idx] = 0.0
            return

        last_obs = cache.get("last_obs", {})
        last_oh = cache.get("last_actions_onehot", {})
        last_idx = cache.get("last_actions_idx", {})
        has_acted = cache.get("has_acted", {})
        for ag in AGENTS:
            if ag in last_obs:
                obs_buf[ag][idx] = np.asarray(last_obs[ag], dtype=np.float32)
            else:
                obs_buf[ag][idx].fill(0.0)
            if ag in last_oh:
                oh_buf[ag][idx] = np.asarray(last_oh[ag], dtype=np.float32)
            else:
                oh_buf[ag][idx].fill(0.0)
            act_buf[ag][idx] = int(last_idx.get(ag, -1))
            acted_buf[ag][idx] = 1.0 if bool(has_acted.get(ag, False)) else 0.0

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Dict[str, Any]:
        """均匀随机采样 batch_size 条转移并返回 GPU/CPU 张量字典。"""
        if self._size == 0:
            raise RuntimeError(f"Ring buffer for {self.agent_id} is empty.")
        indices = np.random.randint(0, self._size, size=int(batch_size))

        batch: Dict[str, Any] = {
            "obs": torch.as_tensor(self.obs[indices], dtype=torch.float32, device=device),
            "state": torch.as_tensor(
                self.state[indices], dtype=torch.float32, device=device
            ),
            "mask": torch.as_tensor(self.mask[indices], dtype=torch.int8, device=device),
            "action": torch.as_tensor(
                self.action[indices], dtype=torch.long, device=device
            ),
            "reward": torch.as_tensor(
                self.reward[indices], dtype=torch.float32, device=device
            ),
            "next_obs": torch.as_tensor(
                self.next_obs[indices], dtype=torch.float32, device=device
            ),
            "next_state": torch.as_tensor(
                self.next_state[indices], dtype=torch.float32, device=device
            ),
            "next_mask": torch.as_tensor(
                self.next_mask[indices], dtype=torch.int8, device=device
            ),
            "done_mask": torch.as_tensor(
                self.done_mask[indices], dtype=torch.float32, device=device
            ),
        }

        if self.store_joint_cache:
            batch["joint_obs"] = {
                ag: torch.as_tensor(
                    self.joint_obs[ag][indices], dtype=torch.float32, device=device
                )
                for ag in AGENTS
            }
            batch["joint_act_onehot"] = {
                ag: torch.as_tensor(
                    self.joint_act_onehot[ag][indices],
                    dtype=torch.float32,
                    device=device,
                )
                for ag in AGENTS
            }
            batch["joint_act_idx"] = {
                ag: torch.as_tensor(
                    self.joint_act_idx[ag][indices], dtype=torch.long, device=device
                )
                for ag in AGENTS
            }
            batch["joint_has_acted"] = {
                ag: torch.as_tensor(
                    self.joint_has_acted[ag][indices],
                    dtype=torch.float32,
                    device=device,
                )
                for ag in AGENTS
            }
            batch["next_joint_obs"] = {
                ag: torch.as_tensor(
                    self.next_joint_obs[ag][indices], dtype=torch.float32, device=device
                )
                for ag in AGENTS
            }
            batch["next_joint_act_onehot"] = {
                ag: torch.as_tensor(
                    self.next_joint_act_onehot[ag][indices],
                    dtype=torch.float32,
                    device=device,
                )
                for ag in AGENTS
            }
            batch["next_joint_act_idx"] = {
                ag: torch.as_tensor(
                    self.next_joint_act_idx[ag][indices], dtype=torch.long, device=device
                )
                for ag in AGENTS
            }
            batch["next_joint_has_acted"] = {
                ag: torch.as_tensor(
                    self.next_joint_has_acted[ag][indices],
                    dtype=torch.float32,
                    device=device,
                )
                for ag in AGENTS
            }
        return batch


class OffPolicyAsyncBuffer:
    """三方分轨异步离策略环形经验池（默认每轨容量 100,000，兼容 MASAC / MATD3 / Async-QMIX）。"""

    def __init__(
        self,
        obs_spec: Optional[Dict[str, Any]] = None,
        capacity: int = 100_000,
        store_joint_cache: bool = True,
        state_dim: Optional[int] = None,
    ) -> None:
        spec = obs_spec if obs_spec is not None else _default_obs_spec()
        obs_dims = dict(spec["obs_dims"])
        act_dims = dict(spec["act_dims"])
        resolved_state_dim = (
            int(state_dim)
            if state_dim is not None
            else int(spec.get("global_state_dim", 25))
        )

        self.capacity = int(capacity)
        self.store_joint_cache = bool(store_joint_cache)
        self._buffers: Dict[str, _AgentRingBuffer] = {
            ag: _AgentRingBuffer(
                agent_id=ag,
                capacity=self.capacity,
                obs_dims=obs_dims,
                act_dims=act_dims,
                state_dim=resolved_state_dim,
                store_joint_cache=self.store_joint_cache,
            )
            for ag in AGENTS
        }
        self._pending: Dict[str, Optional[_PendingStep]] = {ag: None for ag in AGENTS}

    def reset_episode_state(self) -> None:
        """回合开始或结束时清空未闭合的临时 pending 决策槽。"""
        self._pending = {ag: None for ag in AGENTS}

    def record_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        state: np.ndarray,
        mask: np.ndarray,
        action: int,
        joint_cache: Optional[Dict[str, Any]] = None,
    ) -> None:
        """在执行 env.step 前挂起活跃方决策及当前物理事实快照，等待后续转移闭合。"""
        _assert_no_scalar_q(joint_cache)
        self._pending[agent_id] = _PendingStep(
            obs=np.asarray(obs, dtype=np.float32).copy(),
            state=np.asarray(state, dtype=np.float32).copy(),
            mask=np.asarray(mask, dtype=np.int8).copy(),
            action=int(action),
            joint_cache=joint_cache,
        )

    def close_transition(
        self,
        agent_id: str,
        reward: float,
        next_obs: np.ndarray,
        next_state: np.ndarray,
        next_mask: np.ndarray,
        terminated: bool,
        truncated: bool = False,
        next_joint_cache: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """将闭合转移写入对应智能体环形池；若无 pending 决策则安全返回 False。"""
        step = self._pending[agent_id]
        if step is None:
            return False
        self._buffers[agent_id].push(
            obs=step.obs,
            state=step.state,
            mask=step.mask,
            action=step.action,
            reward=reward,
            next_obs=next_obs,
            next_state=next_state,
            next_mask=next_mask,
            terminated=terminated,
            truncated=truncated,
            joint_cache=step.joint_cache,
            next_joint_cache=next_joint_cache,
        )
        self._pending[agent_id] = None
        return True

    def add_transition(
        self,
        agent_id: str,
        obs: np.ndarray,
        state: np.ndarray,
        mask: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_state: np.ndarray,
        next_mask: np.ndarray,
        terminated: bool,
        truncated: bool = False,
        joint_cache: Optional[Dict[str, Any]] = None,
        next_joint_cache: Optional[Dict[str, Any]] = None,
    ) -> None:
        """直接向指定智能体环形池追加单条完整转移（适用于测试或外部同步注入）。"""
        self._buffers[agent_id].push(
            obs=obs,
            state=state,
            mask=mask,
            action=action,
            reward=reward,
            next_obs=next_obs,
            next_state=next_state,
            next_mask=next_mask,
            terminated=terminated,
            truncated=truncated,
            joint_cache=joint_cache,
            next_joint_cache=next_joint_cache,
        )

    def size(self, agent_id: str) -> int:
        """返回指定智能体轨道当前有效样本数。"""
        return self._buffers[agent_id]._size

    def total_size(self) -> int:
        """返回三方轨道累计有效样本总数。"""
        return sum(buf._size for buf in self._buffers.values())

    def can_sample(self, agent_id: str, batch_size: int) -> bool:
        """判断指定智能体轨道样本量是否满足采样批次要求。"""
        return self._buffers[agent_id]._size >= int(batch_size)

    def sample(
        self,
        agent_id: str,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, Any]:
        """从指定智能体轨道均匀采样 mini-batch 张量字典。"""
        return self._buffers[agent_id].sample(batch_size=batch_size, device=device)
