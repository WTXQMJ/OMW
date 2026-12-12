"""面向外部标准 MARL 库（RLlib / CleanRL / Tianshou / PettingZoo）的零重依赖 Flat-Box 空间桥接器。"""

from typing import Any, Dict, Iterator, List, Optional, Tuple

from gymnasium import spaces
import numpy as np

from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig
from env_wrappers.omw_aec_env import OMWAECEnv


AGENT_ORDER: Tuple[str, ...] = ("PA", "TA", "AA")


class _PaddedAECView:
    """将异构 OMWAECEnv 统一零填充为同构 Flat-Box Dict 空间的轻量 PettingZoo AEC 视图。"""

    def __init__(self, aec_env: OMWAECEnv, flat_spaces: Dict[str, Any]) -> None:
        self._aec = aec_env
        self._flat_spaces = flat_spaces
        self.possible_agents: List[str] = list(aec_env.possible_agents)
        self.max_obs_dim: int = int(flat_spaces["max_obs_dim"])
        self.max_act_dim: int = int(flat_spaces["max_act_dim"])

        self.observation_spaces: Dict[str, spaces.Dict] = {
            ag: flat_spaces["padded_observation_space"] for ag in self.possible_agents
        }
        self.action_spaces: Dict[str, spaces.Discrete] = {
            ag: flat_spaces["padded_action_space"] for ag in self.possible_agents
        }
        self.state_space: spaces.Box = flat_spaces["global_state_space"]

    @property
    def agents(self) -> List[str]:
        return self._aec.agents

    @property
    def agent_selection(self) -> Optional[str]:
        return self._aec.agent_selection

    @property
    def rewards(self) -> Dict[str, float]:
        return self._aec.rewards

    @property
    def terminations(self) -> Dict[str, bool]:
        return self._aec.terminations

    @property
    def truncations(self) -> Dict[str, bool]:
        return self._aec.truncations

    @property
    def infos(self) -> Dict[str, Dict[str, Any]]:
        return self._aec.infos

    @property
    def unwrapped(self) -> Any:
        return self._aec.unwrapped

    @property
    def engine(self) -> Any:
        return self._aec.engine

    def observation_space(self, agent: str) -> spaces.Dict:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Discrete:
        return self.action_spaces[agent]

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> None:
        """重置底层 OMWAECEnv（兼容标准 PettingZoo reset 契约）。"""
        self._aec.reset(seed=seed, options=options)

    def _pad_obs_dict(self, agent: str, raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """将单个智能体的观测与掩码零填充至同构最大维度（填充动作位掩码恒为 0）。"""
        obs_pad = np.zeros(self.max_obs_dim, dtype=np.float32)
        obs_raw = np.asarray(raw["observation"], dtype=np.float32)
        obs_pad[: obs_raw.shape[0]] = obs_raw

        mask_pad = np.zeros(self.max_act_dim, dtype=np.int8)
        mask_raw = np.asarray(raw["action_mask"], dtype=np.int8)
        mask_pad[: mask_raw.shape[0]] = mask_raw

        ag_oh = np.zeros(len(AGENT_ORDER), dtype=np.float32)
        if agent in AGENT_ORDER:
            ag_oh[AGENT_ORDER.index(agent)] = 1.0

        return {
            "observation": obs_pad,
            "action_mask": mask_pad,
            "agent_id": ag_oh,
        }

    def observe(self, agent: str) -> Dict[str, np.ndarray]:
        """返回经零填充的同构 Dict 观测（含 observation、action_mask 与 agent_id）。"""
        return self._pad_obs_dict(agent, self._aec.observe(agent))

    def state(self) -> np.ndarray:
        """返回全局状态向量。"""
        return self._aec.state()

    def last(
        self, observe: bool = True
    ) -> Tuple[Optional[Dict[str, np.ndarray]], float, bool, bool, Dict[str, Any]]:
        """返回当前活跃智能体的 (obs, reward, terminated, truncated, info) 五元组。"""
        raw_obs, rew, term, trunc, info = self._aec.last(observe=observe)
        ag = self._aec.agent_selection
        if observe and raw_obs is not None and ag is not None:
            return self._pad_obs_dict(ag, raw_obs), rew, term, trunc, info
        return None, rew, term, trunc, info

    def step(self, action: Optional[int]) -> None:
        """校验动作落在当前智能体合法原生范围内后推进底层 AEC 环境。"""
        ag = self._aec.agent_selection
        if action is not None and ag is not None:
            native_dim = int(self._aec.act_dims[ag])
            if int(action) < 0 or int(action) >= native_dim:
                raise ValueError(
                    f"[_PaddedAECView] 智能体 {ag} 收到越界填充动作 {action} "
                    f"(合法原生动作空间为 0..{native_dim - 1})"
                )
        self._aec.step(action)

    def agent_iter(self, max_iter: int = 2**63) -> Iterator[str]:
        """委托底层 OMWAECEnv 的标准 PettingZoo 迭代器。"""
        return self._aec.agent_iter(max_iter=max_iter)

    def close(self) -> None:
        """兼容标准环境 close() 接口。"""
        return None


class ExternalMARLAdapter:
    """零重依赖外部 MARL 库桥接器：支持原生异构 AEC 与同构零填充 Flat-Box 导出。"""

    def __init__(
        self,
        aec_env: Optional[OMWAECEnv] = None,
        scenario: Optional[ScenarioConfig] = None,
        cfg: Optional[EnvConfig] = None,
        obs_mode: str = "mode_b",
        pad_to_homogeneous: bool = False,
    ) -> None:
        if aec_env is not None:
            self._aec = aec_env
        else:
            self._aec = OMWAECEnv(
                scenario=scenario,
                cfg=cfg,
                obs_mode=obs_mode,
                sync_scenario_cfg=False,
            )
        self.pad_to_homogeneous = bool(pad_to_homogeneous)
        self._flat_spaces = self._build_flat_spaces()

    def _build_flat_spaces(self) -> Dict[str, Any]:
        """根据动态 obs_spec 构造异构与同构（零填充）两套标准 gymnasium 空间规格。"""
        obs_spec = dict(self._aec.obs_spec)
        obs_dims = dict(obs_spec["obs_dims"])
        act_dims = dict(obs_spec["act_dims"])
        global_dim = int(obs_spec["global_state_dim"])

        max_obs_dim = max(int(v) for v in obs_dims.values())
        max_act_dim = max(int(v) for v in act_dims.values())

        per_agent_obs_spaces: Dict[str, spaces.Dict] = {
            ag: spaces.Dict(
                {
                    "observation": spaces.Box(
                        low=-1.0,
                        high=1.0,
                        shape=(int(obs_dims[ag]),),
                        dtype=np.float32,
                    ),
                    "action_mask": spaces.MultiBinary(int(act_dims[ag])),
                }
            )
            for ag in AGENT_ORDER
        }
        per_agent_act_spaces: Dict[str, spaces.Discrete] = {
            ag: spaces.Discrete(int(act_dims[ag])) for ag in AGENT_ORDER
        }

        padded_obs_space = spaces.Dict(
            {
                "observation": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(max_obs_dim,),
                    dtype=np.float32,
                ),
                "action_mask": spaces.MultiBinary(max_act_dim),
                "agent_id": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(len(AGENT_ORDER),),
                    dtype=np.float32,
                ),
            }
        )
        padded_act_space = spaces.Discrete(max_act_dim)
        global_state_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(global_dim,),
            dtype=np.float32,
        )

        return {
            "possible_agents": list(AGENT_ORDER),
            "per_agent_observation_spaces": per_agent_obs_spaces,
            "per_agent_action_spaces": per_agent_act_spaces,
            "padded_observation_space": padded_obs_space,
            "padded_action_space": padded_act_space,
            "global_state_space": global_state_space,
            "max_obs_dim": max_obs_dim,
            "max_act_dim": max_act_dim,
            "obs_spec": obs_spec,
        }

    def export_flat_spaces(self) -> Dict[str, Any]:
        """导出面向外部 MARL 库的 Flat-Box 观测/动作/全局状态空间字典。"""
        return dict(self._flat_spaces)

    def to_aec_env(
        self, pad_to_homogeneous: Optional[bool] = None
    ) -> Any:
        """返回符合 PettingZoo AEC 迭代契约的外部库消费环境（可选开启同构零填充）。"""
        use_pad = (
            self.pad_to_homogeneous
            if pad_to_homogeneous is None
            else bool(pad_to_homogeneous)
        )
        if use_pad:
            return _PaddedAECView(self._aec, self._flat_spaces)
        return self._aec
