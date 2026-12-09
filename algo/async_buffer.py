"""Multi-episode asynchronous trajectory buffer with per-agent GAE computation."""

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch


AGENTS = ("PA", "TA", "AA")


@dataclass
class _PendingStep:
    obs: np.ndarray
    state: np.ndarray
    mask: np.ndarray
    action: int
    log_prob: float
    value: float


class AsyncMAPPOBuffer:
    """Stores asynchronous PA/TA/AA trajectories across multiple episodes.

    Each episode maintains separate per-agent timelines. When an episode ends,
    GAE is computed independently along each agent's own trajectory before
    merging into the multi-episode rollout pool for mini-batch iteration.
    """

    def __init__(self, gamma: float = 0.99, gae_lambda: float = 0.95) -> None:
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self._rollout: Dict[str, Dict[str, List[np.ndarray]]] = {}
        self._ep_steps: Dict[str, List[Tuple[_PendingStep, float, bool]]] = {}
        self._pending: Dict[str, Optional[_PendingStep]] = {}
        self.clear()

    def clear(self) -> None:
        """Reset all stored rollout episodes and active episode state."""
        self._rollout = {
            ag: {
                "obs": [],
                "state": [],
                "mask": [],
                "action": [],
                "log_prob": [],
                "value": [],
                "return": [],
                "advantage": [],
            }
            for ag in AGENTS
        }
        self.reset_episode_state()

    def reset_episode_state(self) -> None:
        """Clear temporary buffers for a single episode."""
        self._ep_steps = {ag: [] for ag in AGENTS}
        self._pending = {ag: None for ag in AGENTS}

    def record_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        state: np.ndarray,
        mask: np.ndarray,
        action: int,
        log_prob: float,
        value: float,
    ) -> None:
        """Record a decision before calling env.step(); closed when transition arrives."""
        assert self._pending[agent_id] is None, (
            f"Agent {agent_id} already has an unclosed pending decision."
        )
        self._pending[agent_id] = _PendingStep(
            obs=np.asarray(obs, dtype=np.float32).copy(),
            state=np.asarray(state, dtype=np.float32).copy(),
            mask=np.asarray(mask, dtype=np.int8).copy(),
            action=int(action),
            log_prob=float(log_prob),
            value=float(value),
        )

    def close_transition(
        self, agent_id: str, reward: float, done: bool
    ) -> None:
        """Attach the realized reward and done flag to agent_id's pending step."""
        step = self._pending[agent_id]
        if step is None:
            return
        self._ep_steps[agent_id].append((step, float(reward), bool(done)))
        self._pending[agent_id] = None

    def finish_episode(
        self,
        terminated: bool,
        last_values: Optional[Dict[str, float]] = None,
    ) -> None:
        """Compute per-agent GAE on the completed episode and append to rollout pool."""
        for ag in AGENTS:
            if self._pending[ag] is not None:
                # Defensive closure if an agent acted but no terminal transition was emitted
                self._ep_steps[ag].append((self._pending[ag], 0.0, True))
                self._pending[ag] = None

            traj = self._ep_steps[ag]
            n_steps = len(traj)
            if n_steps == 0:
                continue

            obs_arr = np.stack([s.obs for s, _, _ in traj], axis=0)
            state_arr = np.stack([s.state for s, _, _ in traj], axis=0)
            mask_arr = np.stack([s.mask for s, _, _ in traj], axis=0)
            act_arr = np.array([s.action for s, _, _ in traj], dtype=np.int64)
            logp_arr = np.array([s.log_prob for s, _, _ in traj], dtype=np.float32)
            val_arr = np.array([s.value for s, _, _ in traj], dtype=np.float32)
            rew_arr = np.array([r for _, r, _ in traj], dtype=np.float32)
            done_arr = np.array([d for _, _, d in traj], dtype=np.float32)

            adv_arr = np.zeros(n_steps, dtype=np.float32)
            bootstrap = 0.0 if terminated else (
                float(last_values.get(ag, 0.0)) if last_values is not None else 0.0
            )

            gae = 0.0
            for t in reversed(range(n_steps)):
                if t == n_steps - 1:
                    # 仅 terminated=True 置 0；truncated=True (步数保险丝) 必须保留 Critic Bootstrap
                    next_non_terminal = 0.0 if terminated else 1.0
                    next_val = bootstrap
                else:
                    next_non_terminal = 1.0 - done_arr[t]
                    next_val = float(val_arr[t + 1])

                delta = rew_arr[t] + self.gamma * next_val * next_non_terminal - val_arr[t]
                gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
                adv_arr[t] = gae

            ret_arr = adv_arr + val_arr

            bucket = self._rollout[ag]
            bucket["obs"].append(obs_arr)
            bucket["state"].append(state_arr)
            bucket["mask"].append(mask_arr)
            bucket["action"].append(act_arr)
            bucket["log_prob"].append(logp_arr)
            bucket["value"].append(val_arr)
            bucket["return"].append(ret_arr)
            bucket["advantage"].append(adv_arr)

        self.reset_episode_state()

    def size(self, agent_id: str) -> int:
        """Return total number of stored transitions for agent_id in current rollout."""
        return sum(len(arr) for arr in self._rollout[agent_id]["action"])

    def get_all_returns(self, agent_id: str, device: torch.device) -> torch.Tensor:
        """Return concatenated return targets (N,) for PopArt statistics update."""
        rets = np.concatenate(self._rollout[agent_id]["return"], axis=0)
        return torch.as_tensor(rets, dtype=torch.float32, device=device)

    def get_batches(
        self,
        agent_id: str,
        num_mini_batches: int,
        normalize_advantage: bool = True,
        device: torch.device = torch.device("cpu"),
    ) -> Iterator[Tuple[torch.Tensor, ...]]:
        """Yield shuffled mini-batches for PPO updates."""
        bucket = self._rollout[agent_id]
        obs = np.concatenate(bucket["obs"], axis=0)
        state = np.concatenate(bucket["state"], axis=0)
        mask = np.concatenate(bucket["mask"], axis=0)
        action = np.concatenate(bucket["action"], axis=0)
        log_prob = np.concatenate(bucket["log_prob"], axis=0)
        value = np.concatenate(bucket["value"], axis=0)
        returns = np.concatenate(bucket["return"], axis=0)
        advantages = np.concatenate(bucket["advantage"], axis=0)

        n_samples = len(action)
        if normalize_advantage and n_samples > 1:
            adv_mean = float(np.mean(advantages))
            adv_std = float(np.std(advantages))
            advantages = (advantages - adv_mean) / (adv_std + 1e-8)

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(mask, dtype=torch.int8, device=device)
        act_t = torch.as_tensor(action, dtype=torch.long, device=device)
        logp_t = torch.as_tensor(log_prob, dtype=torch.float32, device=device)
        val_t = torch.as_tensor(value, dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=device)

        effective_mb = max(1, min(num_mini_batches, n_samples))
        batch_size = max(1, n_samples // effective_mb)
        perm = torch.randperm(n_samples, device=device)

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) == 0:
                continue
            yield (
                obs_t[idx],
                state_t[idx],
                mask_t[idx],
                act_t[idx],
                logp_t[idx],
                val_t[idx],
                ret_t[idx],
                adv_t[idx],
            )
