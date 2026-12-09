"""零重依赖 PettingZoo AEC 鸭子协议封装器，无侵入实现终局掩码补齐与 Mode A 中间插入拼接。"""

from dataclasses import replace
from typing import Any, Dict, Iterator, List, Optional, Tuple
import numpy as np
from gymnasium import spaces

from config.env_config import EnvConfig
from config.scenario_schema import (
    ScenarioConfig,
    apply_scenario_cost_rates,
    build_default_26_item_scenario,
)
from env.omw_env import OMWEnv, TransitionTuple
from env.state_arrays import BED_IDLE


class OMWAECEnv:
    """将冻结的异步 OMWEnv 封装为兼容 PettingZoo AEC 协议与原生 step_async 的通用环境。"""

    metadata: Dict[str, Any] = {"name": "omw_aec_v1", "is_parallelizable": False}

    def __init__(
        self,
        scenario: Optional[ScenarioConfig] = None,
        cfg: Optional[EnvConfig] = None,
        obs_mode: str = "mode_b",
        base_env: Optional[OMWEnv] = None,
        sync_scenario_cfg: bool = True,
    ) -> None:
        if obs_mode not in ("mode_b", "mode_a"):
            raise ValueError(f"obs_mode 仅支持 'mode_b' 或 'mode_a'，当前: {obs_mode!r}")
        self.obs_mode = obs_mode

        if base_env is not None:
            self._env = base_env
        else:
            resolved_sc = (
                scenario if scenario is not None else build_default_26_item_scenario()
            )
            raw_cfg = cfg if cfg is not None else EnvConfig()
            resolved_cfg = (
                apply_scenario_cost_rates(raw_cfg, resolved_sc)
                if sync_scenario_cfg
                else replace(raw_cfg)
            )
            self._env = OMWEnv(scenario=resolved_sc, cfg=resolved_cfg)

        self.possible_agents: List[str] = ["PA", "TA", "AA"]
        self.agents: List[str] = []
        self.agent_selection: Optional[str] = None
        self._progress: float = 0.0

        # 动态探测底层观测与全局状态维度，杜绝下游网络硬编码常数
        self.obs_spec: Dict[str, Any] = self._build_obs_spec()
        self.act_dims: Dict[str, int] = dict(self.obs_spec["act_dims"])
        self.obs_dims: Dict[str, int] = dict(self.obs_spec["obs_dims"])

        self.action_spaces: Dict[str, spaces.Discrete] = {
            ag: spaces.Discrete(self.act_dims[ag]) for ag in self.possible_agents
        }
        self.observation_spaces: Dict[str, spaces.Dict] = {
            ag: spaces.Dict(
                {
                    "observation": spaces.Box(
                        low=-1.0,
                        high=1.0,
                        shape=(self.obs_dims[ag],),
                        dtype=np.float32,
                    ),
                    "action_mask": spaces.MultiBinary(self.act_dims[ag]),
                }
            )
            for ag in self.possible_agents
        }

        self.rewards: Dict[str, float] = {ag: 0.0 for ag in self.possible_agents}
        self._cumulative_rewards: Dict[str, float] = {
            ag: 0.0 for ag in self.possible_agents
        }
        self.terminations: Dict[str, bool] = {ag: False for ag in self.possible_agents}
        self.truncations: Dict[str, bool] = {ag: False for ag in self.possible_agents}
        self.infos: Dict[str, Dict[str, Any]] = {ag: {} for ag in self.possible_agents}

        self._latest_obs: Dict[str, np.ndarray] = {}
        self._latest_mask: Dict[str, np.ndarray] = {}
        self._latest_global_state: np.ndarray = np.zeros(
            self.obs_spec["global_state_dim"], dtype=np.float32
        )
        self._last_info: Dict[str, Any] = {}
        self._in_terminal_phase: bool = False

    # =========================================================================
    # 只读透传属性（供物理解码器 bind_env 与护栏校验安全读取）
    # =========================================================================
    @property
    def unwrapped(self) -> OMWEnv:
        """返回底层冻结的 OMWEnv 实例。"""
        return self._env

    @property
    def engine(self) -> Any:
        """返回底层只读 DESEngine 引用。"""
        return self._env.engine

    @property
    def scenario(self) -> ScenarioConfig:
        """返回当前加载的 ScenarioConfig。"""
        return self._env.scenario

    @property
    def cfg(self) -> EnvConfig:
        """返回当前生效的 EnvConfig。"""
        return self._env.cfg

    @property
    def alpha(self) -> float:
        """返回当前回合生效的 PBRS 系数 alpha。"""
        return self._env.alpha

    @property
    def soft_mask_on(self) -> bool:
        """返回当前回合软掩码开启状态。"""
        return self._env.soft_mask_on

    def observation_space(self, agent: str) -> spaces.Dict:
        """按 PettingZoo v1.24+ 规范返回指定智能体的观测空间。"""
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Discrete:
        """按 PettingZoo v1.24+ 规范返回指定智能体的动作空间。"""
        return self.action_spaces[agent]

    def set_progress(self, progress: float) -> None:
        """设置下次 reset() 时生效的归一化训练进度 p in [0, 1]。"""
        self._progress = float(np.clip(progress, 0.0, 1.0))

    # =========================================================================
    # 动态维度探测、Mode A 中间插入拼接与终局差异化掩码补齐
    # =========================================================================
    def _build_obs_spec(self) -> Dict[str, Any]:
        """探测底层 ObsBuilder 原生维度并生成动态 obs_spec 字典。"""
        k_win = int(self._env.cfg.k_window)
        pa_slot_dim = int(getattr(self._env.obs_builder, "pa_slot_dim", 4))

        raw_all = self._env.obs_builder.build_all(self._env.engine)
        raw_global = self._env.obs_builder.build_global_state(
            self._env.engine, active_agent=None, entity_id=0, append_agent_id=False
        )

        base_global_dim = int(raw_global.shape[0])
        base_pa_dim = int(raw_all["PA"].shape[0])
        base_pa_ctx_dim = base_pa_dim - k_win * pa_slot_dim
        if base_pa_ctx_dim <= 0:
            raise RuntimeError(
                f"PA 观测维度异常: raw_dim={base_pa_dim}, k_window={k_win}, slot_dim={pa_slot_dim}"
            )
        base_ta_dim = int(raw_all["TA"].shape[0])
        base_aa_dim = int(raw_all["AA"].shape[0])

        if self.obs_mode == "mode_a":
            pa_ctx_dim = base_pa_ctx_dim + base_global_dim
            pa_obs_dim = pa_ctx_dim + k_win * pa_slot_dim
            ta_obs_dim = base_ta_dim + base_global_dim
            aa_obs_dim = base_aa_dim + base_global_dim
        else:
            pa_ctx_dim = base_pa_ctx_dim
            pa_obs_dim = base_pa_dim
            ta_obs_dim = base_ta_dim
            aa_obs_dim = base_aa_dim

        return {
            "obs_mode": self.obs_mode,
            "k_window": k_win,
            "base_pa_ctx_dim": base_pa_ctx_dim,
            "pa_ctx_dim": pa_ctx_dim,
            "pa_slot_dim": pa_slot_dim,
            "pa_obs_dim": pa_obs_dim,
            "base_ta_obs_dim": base_ta_dim,
            "ta_obs_dim": ta_obs_dim,
            "base_aa_obs_dim": base_aa_dim,
            "aa_obs_dim": aa_obs_dim,
            "obs_dims": {"PA": pa_obs_dim, "TA": ta_obs_dim, "AA": aa_obs_dim},
            "global_state_dim": base_global_dim,
            "global_state_onehot_dim": base_global_dim + 3,
            "act_dims": {"PA": k_win + 1, "TA": 3, "AA": 4},
        }

    def _transform_obs(
        self, agent_id: str, raw_obs: np.ndarray, s_global: np.ndarray
    ) -> np.ndarray:
        """按 obs_mode 转换局部观测；mode_a 下在 PA context 与 slots 中间插入 s_global。"""
        obs_f32 = np.asarray(raw_obs, dtype=np.float32)
        if self.obs_mode == "mode_b":
            return obs_f32

        g_f32 = np.asarray(s_global, dtype=np.float32)
        if agent_id == "PA":
            ctx_cut = int(self.obs_spec["base_pa_ctx_dim"])
            return np.concatenate(
                [obs_f32[:ctx_cut], g_f32, obs_f32[ctx_cut:]], axis=0
            ).astype(np.float32)
        return np.concatenate([obs_f32, g_f32], axis=0).astype(np.float32)

    def _resolve_terminal_mask(
        self, agent_id: str, terminated: bool, truncated: bool
    ) -> np.ndarray:
        """为终局步补齐 next_mask：terminated 返回全 1 占位，truncated 返回真实硬掩码。"""
        act_dim = self.act_dims[agent_id]
        if terminated or not truncated:
            return np.ones(act_dim, dtype=np.int8)

        # 步数保险丝截断（truncated=True, terminated=False）需保留真实硬掩码供 Bootstrap
        eng = self._env.engine
        fel_empty = len(eng.fel) == 0
        if agent_id == "PA":
            idle_beds = np.flatnonzero(eng.state.bed_state == BED_IDLE)
            eid = int(idle_beds[0]) if len(idle_beds) > 0 else 0
        else:
            eid = 0
        hard_mask = np.asarray(
            self._env.masker.get_mask(
                agent_id, eid, eng, fel_empty=fel_empty, soft_mask=False
            ),
            dtype=np.int8,
        ).copy()
        if int(np.sum(hard_mask)) == 0:
            hard_mask[0] = 1
        return hard_mask

    # =========================================================================
    # 高速原生异步接口（供项目内 On-Policy / Off-Policy Trainer 与评测器调用）
    # =========================================================================
    def reset_async(
        self, seed: Optional[int] = None, progress: Optional[float] = None
    ) -> Tuple[Optional[str], Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        """重置环境并返回 (active_agent, transformed_obs, mask, patched_info)。"""
        if progress is not None:
            self.set_progress(progress)

        ag, raw_obs, raw_mask, info = self._env.reset(
            seed=seed, progress=self._progress
        )
        s_global = np.asarray(info["global_state"], dtype=np.float32)
        self._latest_global_state = s_global

        # 初始化三方缓存观测与掩码，支持任意时刻调用 observe(agent)
        raw_all = self._env.obs_builder.build_all(self._env.engine)
        for p_ag in self.possible_agents:
            self._latest_obs[p_ag] = self._transform_obs(p_ag, raw_all[p_ag], s_global)
            self._latest_mask[p_ag] = np.ones(self.act_dims[p_ag], dtype=np.int8)

        self.rewards = {a: 0.0 for a in self.possible_agents}
        self._cumulative_rewards = {a: 0.0 for a in self.possible_agents}
        is_term = bool(info["terminated"])
        is_trunc = bool(info["truncated"])
        self.terminations = {a: is_term for a in self.possible_agents}
        self.truncations = {a: is_trunc for a in self.possible_agents}

        patched_info = dict(info)
        if ag is not None and raw_obs is not None and raw_mask is not None:
            trans_obs = self._transform_obs(ag, raw_obs, s_global)
            mask_i8 = np.asarray(raw_mask, dtype=np.int8)
            self._latest_obs[ag] = trans_obs
            self._latest_mask[ag] = mask_i8
            patched_info["next_obs"] = trans_obs
            patched_info["next_mask"] = mask_i8
            self.agents = list(self.possible_agents)
            self.agent_selection = ag
            self._in_terminal_phase = False
        else:
            patched_info["next_obs"] = None
            patched_info["next_mask"] = None
            self.agents = []
            self.agent_selection = None
            self._in_terminal_phase = True

        self._last_info = patched_info
        self.infos = {a: dict(patched_info) for a in self.possible_agents}
        return ag, patched_info["next_obs"], patched_info["next_mask"], patched_info

    def step_async(
        self, active_agent: str, action: int
    ) -> Tuple[Optional[str], Dict[str, TransitionTuple], Dict[str, Any]]:
        """执行异步单步，补齐终局 next_mask 并完成 Mode A 观测拼接。"""
        next_ag, raw_transitions, info = self._env.step(active_agent, int(action))
        s_global = np.asarray(info["global_state"], dtype=np.float32)
        self._latest_global_state = s_global

        is_term = bool(info["terminated"])
        is_trunc = bool(info["truncated"])
        self.rewards = {a: 0.0 for a in self.possible_agents}

        patched_transitions: Dict[str, TransitionTuple] = {}
        for t_ag, (rew, raw_next_obs, raw_next_mask, t_term, t_trunc) in raw_transitions.items():
            trans_next_obs = self._transform_obs(t_ag, raw_next_obs, s_global)
            if raw_next_mask is None:
                resolved_mask = self._resolve_terminal_mask(
                    t_ag, bool(t_term), bool(t_trunc)
                )
            else:
                resolved_mask = np.asarray(raw_next_mask, dtype=np.int8)

            patched_transitions[t_ag] = (
                float(rew),
                trans_next_obs,
                resolved_mask,
                bool(t_term),
                bool(t_trunc),
            )
            self._latest_obs[t_ag] = trans_next_obs
            self._latest_mask[t_ag] = resolved_mask
            self.rewards[t_ag] = float(rew)
            self._cumulative_rewards[t_ag] += float(rew)

        patched_info = dict(info)
        if next_ag is not None and info["next_obs"] is not None and info["next_mask"] is not None:
            next_obs_trans = self._transform_obs(next_ag, info["next_obs"], s_global)
            next_mask_i8 = np.asarray(info["next_mask"], dtype=np.int8)
            self._latest_obs[next_ag] = next_obs_trans
            self._latest_mask[next_ag] = next_mask_i8
            patched_info["next_obs"] = next_obs_trans
            patched_info["next_mask"] = next_mask_i8
            self.agent_selection = next_ag
        else:
            # 终局时同步补齐所有未在 transitions 中出现的智能体最终观测与掩码
            raw_all = self._env.obs_builder.build_all(self._env.engine)
            for p_ag in self.possible_agents:
                if p_ag not in patched_transitions:
                    self._latest_obs[p_ag] = self._transform_obs(
                        p_ag, raw_all[p_ag], s_global
                    )
                    self._latest_mask[p_ag] = self._resolve_terminal_mask(
                        p_ag, is_term, is_trunc
                    )
            patched_info["next_obs"] = None
            patched_info["next_mask"] = None
            self.terminations = {a: is_term for a in self.possible_agents}
            self.truncations = {a: is_trunc for a in self.possible_agents}
            self._in_terminal_phase = True
            self.agent_selection = self.agents[0] if self.agents else None

        self._last_info = patched_info
        self.infos = {a: dict(patched_info) for a in self.possible_agents}
        return next_ag, patched_transitions, patched_info

    # =========================================================================
    # PettingZoo AEC 标准协议方法（供外部标准 MARL 库与 agent_iter 调用）
    # =========================================================================
    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> None:
        """PettingZoo AEC 标准 reset(seed, options) 接口。"""
        prog = (
            float(options["progress"])
            if (isinstance(options, dict) and "progress" in options)
            else None
        )
        self.reset_async(seed=seed, progress=prog)

    def observe(self, agent: str) -> Dict[str, np.ndarray]:
        """返回指定智能体的标准观测字典 {'observation': ..., 'action_mask': ...}。"""
        return {
            "observation": self._latest_obs[agent].copy(),
            "action_mask": self._latest_mask[agent].copy(),
        }

    def action_mask(self, agent: Optional[str] = None) -> np.ndarray:
        """返回指定（或当前选中）智能体的合法动作二值掩码。"""
        target = agent if agent is not None else self.agent_selection
        if target is None:
            raise RuntimeError("当前无活跃智能体，无法获取默认 action_mask")
        return self._latest_mask[target].copy()

    def global_state(self, append_agent_id: bool = False) -> np.ndarray:
        """返回 25 维（或附加 3 维活跃智能体 One-Hot 后的 28 维）全局状态向量。"""
        return self._env.get_global_state(append_agent_id=append_agent_id)

    def state(self) -> np.ndarray:
        """PettingZoo 标准全局状态接口（等价于 25 维 global_state）。"""
        return self.global_state(append_agent_id=False)

    def last(
        self, observe: bool = True
    ) -> Tuple[Optional[Dict[str, np.ndarray]], float, bool, bool, Dict[str, Any]]:
        """返回当前 agent_selection 的 (obs_dict, cumulative_reward, term, trunc, info)。"""
        ag = self.agent_selection
        if ag is None:
            raise RuntimeError("回合已结束或尚未调用 reset()，agent_selection 为 None")
        obs = self.observe(ag) if observe else None
        return (
            obs,
            float(self._cumulative_rewards[ag]),
            bool(self.terminations[ag]),
            bool(self.truncations[ag]),
            dict(self.infos[ag]),
        )

    def step(self, action: Optional[int]) -> None:
        """PettingZoo AEC 标准单参 step(action)；终局消费阶段接受 action=None。"""
        ag = self.agent_selection
        if ag is None:
            raise RuntimeError("当前无活跃智能体，请先调用 reset()")

        if self.terminations[ag] or self.truncations[ag]:
            if action is not None:
                raise ValueError(
                    f"智能体 {ag} 已处于终止/截断态，PettingZoo AEC 规范要求传入 step(None)，实际收到: {action}"
                )
            self._cumulative_rewards[ag] = 0.0
            if ag in self.agents:
                self.agents.remove(ag)
            self.agent_selection = self.agents[0] if self.agents else None
            return

        if action is None:
            raise ValueError(f"活跃智能体 {ag} 尚未终止，动作不能为 None")

        # 清零当前行动方已由 last() 领取的累计奖励，再推进到底层下一决策事件
        self._cumulative_rewards[ag] = 0.0
        self.step_async(ag, int(action))

    def agent_iter(self, max_iter: int = 2**63) -> Iterator[str]:
        """PettingZoo AEC 标准智能体迭代器，直至全部智能体消费完终局步退出。"""
        count = 0
        while self.agent_selection is not None and count < max_iter:
            yield self.agent_selection
            count += 1

    def close(self) -> None:
        """关闭环境释放资源（无外部句柄时为空操作）。"""
