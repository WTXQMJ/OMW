"""离策略多智能体联合估值所需的非活跃方上步物理事实只读缓存封装器。"""

from typing import Any, Dict, Iterator, Optional, Tuple
import numpy as np

from env.omw_env import TransitionTuple
from env_wrappers.omw_aec_env import OMWAECEnv


class JointActionCacheWrapper:
    """包装 OMWAECEnv，维护三方最近一次生效的 (last_obs, last_action_onehot, has_acted) 缓存。"""

    def __init__(self, aec_env: OMWAECEnv) -> None:
        self._aec = aec_env
        self._last_obs: Dict[str, np.ndarray] = {}
        self._last_actions_onehot: Dict[str, np.ndarray] = {}
        self._last_actions_idx: Dict[str, int] = {}
        self._has_acted: Dict[str, bool] = {}
        self._active_agent: Optional[str] = None
        self._reset_cache()

    def _reset_cache(self) -> None:
        """在回合开始时将三方历史观测与动作 One-Hot 重置为全 0 且 has_acted=False。"""
        for ag in self._aec.possible_agents:
            obs_dim = int(self._aec.obs_dims[ag])
            act_dim = int(self._aec.act_dims[ag])
            self._last_obs[ag] = np.zeros(obs_dim, dtype=np.float32)
            self._last_actions_onehot[ag] = np.zeros(act_dim, dtype=np.float32)
            self._last_actions_idx[ag] = -1
            self._has_acted[ag] = False
        self._active_agent = None

    def _record_agent_decision(self, agent_id: str, action: int) -> None:
        """记录当前活跃智能体本次决策的观测向量与动作 One-Hot。"""
        obs_dict = self._aec.observe(agent_id)
        self._last_obs[agent_id] = obs_dict["observation"].copy()

        onehot = np.zeros(self._aec.act_dims[agent_id], dtype=np.float32)
        onehot[int(action)] = 1.0
        self._last_actions_onehot[agent_id] = onehot
        self._last_actions_idx[agent_id] = int(action)
        self._has_acted[agent_id] = True
        self._active_agent = agent_id

    def get_joint_cache(self, active_agent: Optional[str] = None) -> Dict[str, Any]:
        """返回三方历史物理事实的深拷贝只读字典（严禁包含任何标量 Q 值）。"""
        resolved_active = (
            active_agent if active_agent is not None else self._active_agent
        )
        return {
            "last_obs": {ag: arr.copy() for ag, arr in self._last_obs.items()},
            "last_actions_onehot": {
                ag: arr.copy() for ag, arr in self._last_actions_onehot.items()
            },
            "last_actions_idx": dict(self._last_actions_idx),
            "has_acted": dict(self._has_acted),
            "active_agent": resolved_active,
        }

    def reset_async(
        self, seed: Optional[int] = None, progress: Optional[float] = None
    ) -> Tuple[Optional[str], Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        """重置环境与联合缓存，并在 info['joint_cache'] 中附带初始全 0 缓存快照。"""
        self._reset_cache()
        ag, obs, mask, info = self._aec.reset_async(seed=seed, progress=progress)
        self._active_agent = ag
        info["joint_cache"] = self.get_joint_cache(active_agent=ag)
        for p_ag in self._aec.possible_agents:
            self._aec.infos[p_ag]["joint_cache"] = self.get_joint_cache(active_agent=ag)
        return ag, obs, mask, info

    def step_async(
        self, active_agent: str, action: int
    ) -> Tuple[Optional[str], Dict[str, TransitionTuple], Dict[str, Any]]:
        """在推进物理步前记录活跃方动作事实，并在返回 info 中附带 pre/post 联合缓存快照。"""
        # 决策前快照：保留全部智能体在本次动作落地前的上步事实（供离策略经验池提取非活跃方状态）
        pre_cache = self.get_joint_cache(active_agent=active_agent)
        self._record_agent_decision(active_agent, int(action))
        joint_snapshot = self.get_joint_cache(active_agent=active_agent)

        next_ag, transitions, info = self._aec.step_async(active_agent, int(action))
        info["pre_joint_cache"] = pre_cache
        info["joint_cache"] = joint_snapshot
        for p_ag in self._aec.possible_agents:
            self._aec.infos[p_ag]["pre_joint_cache"] = pre_cache
            self._aec.infos[p_ag]["joint_cache"] = joint_snapshot
        return next_ag, transitions, info

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> None:
        """兼容 PettingZoo AEC 标准 reset(seed, options) 接口。"""
        prog = (
            float(options["progress"])
            if (isinstance(options, dict) and "progress" in options)
            else None
        )
        self.reset_async(seed=seed, progress=prog)

    def step(self, action: Optional[int]) -> None:
        """兼容 PettingZoo AEC 标准 step(action) 接口并同步更新联合动作缓存。"""
        ag = self._aec.agent_selection
        if ag is None:
            raise RuntimeError("当前无活跃智能体，请先调用 reset()")
        if self._aec.terminations[ag] or self._aec.truncations[ag]:
            self._aec.step(action)
            return
        if action is None:
            raise ValueError(f"活跃智能体 {ag} 尚未终止，动作不能为 None")

        self._aec._cumulative_rewards[ag] = 0.0
        self.step_async(ag, int(action))

    def agent_iter(self, max_iter: int = 2**63) -> Iterator[str]:
        """委托底层 OMWAECEnv 的 PettingZoo 智能体迭代器。"""
        return self._aec.agent_iter(max_iter=max_iter)

    def __getattr__(self, name: str) -> Any:
        """将未覆写的只读属性与辅助方法透传给底层 OMWAECEnv。"""
        return getattr(self._aec, name)
