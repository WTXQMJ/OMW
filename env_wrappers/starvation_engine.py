"""高层固定共享塔吊 S 曲线断供归责引擎与观测扩展（100% 保持 env/ 冻结零改动）。"""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from agents.heuristic_agent import HeuristicAgent
from config.env_config import EnvConfig
from config.perturbation_schema import PerturbationConfig
from config.scenario_schema import ScenarioConfig
from env.des_engine import DESEngine
from env.obs_builder import ObsBuilder
from env.omw_env import OMWEnv
from env.state_arrays import STATUS_DONE, STATUS_FACTORY, STATUS_SITE_BUF, TRUCK_SITE
from env_wrappers.stochastic_engine import (
    StochasticActionMasker,
    StochasticDESEngine,
    StochasticObsBuilder,
    StochasticOMWEnv,
)


# 进程内 S 曲线缓存，避免训练 reset() 重复前向仿真
_S_CURVE_MEM_CACHE: Dict[str, np.ndarray] = {}


def _scenario_cache_key(scenario: ScenarioConfig) -> str:
    """基于算例名称、规模、交期与拓扑指纹生成唯一缓存键。"""
    sig_payload = {
        "name": scenario.name,
        "n_items": scenario.n_items,
        "t_deadline": float(scenario.t_deadline),
        "m_beds": int(scenario.m_beds),
        "v_total": int(scenario.v_total),
        "edges_len": len(scenario.edges),
        "proc_sum": round(sum(float(it.proc_time) for it in scenario.items), 4),
    }
    digest = hashlib.md5(
        json.dumps(sig_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:10]
    return f"{scenario.name}_{digest}"


def compute_or_load_s_curve(
    scenario: ScenarioConfig,
    cfg: Optional[EnvConfig] = None,
    cache_dir: Optional[Path] = None,
) -> np.ndarray:
    """用确定性 Heuristic (EDD/JIT) 预计算并缓存基准吊装开工时间 S 曲线 T_curve[0..N-1]。"""
    key = _scenario_cache_key(scenario)
    if key in _S_CURVE_MEM_CACHE:
        return _S_CURVE_MEM_CACHE[key].copy()

    disk_path: Optional[Path] = None
    if cache_dir is not None:
        disk_path = Path(cache_dir) / f"{key}_s_curve.json"
        if disk_path.exists():
            with disk_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            arr = np.asarray(data["t_curve"], dtype=np.float64)
            if len(arr) == scenario.n_items:
                _S_CURVE_MEM_CACHE[key] = arr
                return arr.copy()

    # 使用冻结原生 OMWEnv（无扰动、关闭软掩码与 PBRS）前向仿真 1 次采集基准吊装开始时间
    base_cfg = replace(
        cfg if cfg is not None else EnvConfig(),
        crane_billing_mode="legacy",
        enable_mask_annealing=False,
        soft_mask_anneal_end=0.0,
        alpha_init=0.0,
        qc_fail_prob=0.0,
        enable_trace=False,
    )
    ref_env = OMWEnv(scenario=scenario, cfg=base_cfg)
    hoist_starts: List[float] = []
    orig_apply = ref_env.engine.apply_action

    def _tracked_apply(agent_id: str, entity_id: int, action: int) -> float:
        if agent_id == "AA" and action in (1, 3):
            hoist_starts.append(float(ref_env.engine.state.t_now))
        return orig_apply(agent_id, entity_id, action)

    ref_env.engine.apply_action = _tracked_apply  # type: ignore[method-assign]
    policy = HeuristicAgent(k_window=base_cfg.k_window)
    policy.reset_episode()
    ag, obs, mask, _ = ref_env.reset(seed=0, progress=1.0)
    while ag is not None:
        act = policy.select_action(ag, obs, mask, deterministic=True)
        ag, _, _ = ref_env.step(ag, act)
        if ag is not None:
            obs = ref_env.current_obs
            mask = ref_env.current_mask

    # 若极端算例未全部吊装，尾部以 t_deadline 兜底补齐长度 N
    n_items = scenario.n_items
    if len(hoist_starts) < n_items:
        pad_t = float(scenario.t_deadline)
        hoist_starts.extend([pad_t] * (n_items - len(hoist_starts)))
    arr = np.sort(np.asarray(hoist_starts[:n_items], dtype=np.float64))

    _S_CURVE_MEM_CACHE[key] = arr
    if disk_path is not None:
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        with disk_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "scenario_name": scenario.name,
                    "n_items": n_items,
                    "t_curve": [round(float(x), 6) for x in arr.tolist()],
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
    return arr.copy()


class StarvationCostMixin:
    """S 曲线断供归责计费 Mixin：可同时混入 DESEngine 与 StochasticDESEngine。"""

    def _init_starvation_state(
        self,
        s_curve: Optional[np.ndarray] = None,
        s_curve_cache_dir: Optional[Path] = None,
    ) -> None:
        self._s_curve_cache_dir = s_curve_cache_dir
        if s_curve is not None:
            self.s_curve = np.asarray(s_curve, dtype=np.float64).copy()
        elif self.cfg.crane_billing_mode == "s_curve":
            self.s_curve = compute_or_load_s_curve(
                self.scenario, self.cfg, cache_dir=s_curve_cache_dir
            )
        else:
            self.s_curve = np.zeros(self.scenario.n_items, dtype=np.float64)

    def get_current_starve_trigger(self) -> Optional[float]:
        """返回当前累计完工进度对应的断供触发红线 T_trigger；全部完工返回 None。"""
        n_done = int(np.sum(self.state.status == STATUS_DONE))
        if n_done >= len(self.s_curve):
            return None
        return float(self.s_curve[n_done]) + float(self.cfg.starve_buf_h)

    def get_pc_window_slack_norm(self) -> float:
        """返回归一化断供时间窗裕度 clip((T_trigger - t_now) / S_ref, -1, 1)。"""
        t_trigger = self.get_current_starve_trigger()
        if t_trigger is None:
            return 1.0
        s_ref = max(float(self.cfg.s_ref), 1e-6)
        return float(np.clip((t_trigger - float(self.state.t_now)) / s_ref, -1.0, 1.0))

    def integrate_continuous_cost(self, t_prev: float, t_next: float) -> float:
        """在 s_curve 模式下按 S 曲线解析分段积分断供窝工，写入 crane_idle 键保持兼容。"""
        if self.cfg.crane_billing_mode != "s_curve":
            return super().integrate_continuous_cost(t_prev, t_next)  # type: ignore[misc]

        dt = t_next - t_prev
        if dt <= 0.0:
            return 0.0

        st = self.state
        n_inv = float(np.sum(st.status == STATUS_FACTORY))
        n_site = float(np.sum(st.status == STATUS_SITE_BUF))

        c_hold_dt = self.cfg.c_hold * n_inv * dt
        c_site_dt = self.cfg.c_site_occ * n_site * dt

        # S 曲线解析分段断供窝工积分（n_done >= N 越界防护）
        n_done = int(np.sum(st.status == STATUS_DONE))
        if n_done >= len(self.s_curve) or st.crane_busy:
            c_crane_dt = 0.0
        else:
            t_trigger = float(self.s_curve[n_done]) + float(self.cfg.starve_buf_h)
            dt_starve = max(0.0, t_next - max(t_prev, t_trigger))
            c_crane_dt = float(self.cfg.c_starve) * dt_starve

        parked = np.flatnonzero(st.truck_state == TRUCK_SITE)
        if len(parked) > 0:
            free_ends = st.truck_arrive_t[parked] + self.cfg.t_free_wait
            billable = np.maximum(0.0, t_next - np.maximum(t_prev, free_ends))
            c_dem_dt = self.cfg.c_demurrage * float(np.sum(billable))
        else:
            c_dem_dt = 0.0

        self.cost_breakdown["hold"] += c_hold_dt
        self.cost_breakdown["site_occ"] += c_site_dt
        self.cost_breakdown["crane_idle"] += c_crane_dt
        self.cost_breakdown["demurrage"] += c_dem_dt

        delta_total = c_hold_dt + c_site_dt + c_crane_dt + c_dem_dt
        self.total_cost += delta_total
        return delta_total


class StarvationObsMixin:
    """在 PA/TA/AA 及全局 Critic 观测中追加 1 维 pc_window_slack_norm，并支持 PA 槽位 4->7 维扩展。"""

    @property
    def pa_slot_dim(self) -> int:
        """动态暴露 PA 槽位特征维度供 OMWAECEnv.obs_spec 探测。"""
        return 7 if bool(getattr(self.cfg, "enable_slot_dag_ext", False)) else 4

    def _slack_feat(self, engine: DESEngine) -> np.ndarray:
        val = (
            engine.get_pc_window_slack_norm()
            if hasattr(engine, "get_pc_window_slack_norm")
            else 0.0
        )
        return np.array([val], dtype=np.float32)

    def _build_slot_dag_ext(self, engine: DESEngine) -> np.ndarray:
        """为 K 个候选槽位各计算 3 维扩展特征：[下游关键路径松弛度, 后继扇出度, 模具释放倒计时]。"""
        st = engine.state
        k_win = int(self.cfg.k_window)
        window = st.get_rolling_window()
        s_ref = max(float(self.cfg.s_ref), 1e-6)
        t_cycle_ref = max(float(self.cfg.t_cycle_ref), 1e-6)
        fanout_denom = max(1.0, float(st.n_items) * 0.25)
        ext = np.zeros((k_win, 3), dtype=np.float32)

        for k in range(k_win):
            item_id = int(window[k])
            if item_id < 0:
                continue
            # 1. 下游关键路径松弛度
            cp_slack = float(st.latest_start[item_id]) - float(st.t_now)
            ext[k, 0] = float(np.clip(cp_slack / s_ref, -1.0, 1.0))
            # 2. 后继节点扇出度
            n_children = len(st.dag_children[item_id])
            ext[k, 1] = float(np.clip(float(n_children) / fanout_denom, 0.0, 1.0))
            # 3. 对应模具组释放倒计时（有空闲模具时为 0）
            m_grp = int(st.mold_group[st.mold_type[item_id]])
            if int(st.mold_locked[m_grp]) < int(st.mold_total[m_grp]):
                ext[k, 2] = 0.0
            else:
                min_rem = t_cycle_ref
                for b in range(st.m_beds):
                    b_item = int(st.bed_item[b])
                    if b_item >= 0 and int(st.mold_group[st.mold_type[b_item]]) == m_grp:
                        rem = max(0.0, float(st.bed_free_t[b]) - float(st.t_now))
                        if rem < min_rem:
                            min_rem = rem
                ext[k, 2] = float(np.clip(min_rem / t_cycle_ref, 0.0, 1.0))
        return ext

    def build_pa_obs(self, bed_id: int, engine: DESEngine) -> np.ndarray:
        """将 pc_window_slack_norm 插在 PA context(7) 末尾，可选将槽位由 4 维扩至 7 维。"""
        base = super().build_pa_obs(bed_id, engine)  # type: ignore[misc]
        ctx = base[:7]
        raw_slots = base[7:].reshape(int(self.cfg.k_window), 4)

        if self.cfg.crane_billing_mode == "s_curve":
            ctx = np.concatenate([ctx, self._slack_feat(engine)]).astype(np.float32)

        if bool(getattr(self.cfg, "enable_slot_dag_ext", False)):
            ext_3 = self._build_slot_dag_ext(engine)
            slots = np.concatenate([raw_slots, ext_3], axis=1).reshape(-1)
        else:
            slots = raw_slots.reshape(-1)
        return np.concatenate([ctx, slots]).astype(np.float32)

    def build_ta_obs(self, engine: DESEngine) -> np.ndarray:
        """在 TA 观测末尾追加 1 维 pc_window_slack_norm。"""
        base = super().build_ta_obs(engine)  # type: ignore[misc]
        if self.cfg.crane_billing_mode != "s_curve":
            return base
        return np.concatenate([base, self._slack_feat(engine)]).astype(np.float32)

    def build_aa_obs(self, engine: DESEngine) -> np.ndarray:
        """在 AA 观测末尾追加 1 维 pc_window_slack_norm。"""
        base = super().build_aa_obs(engine)  # type: ignore[misc]
        if self.cfg.crane_billing_mode != "s_curve":
            return base
        return np.concatenate([base, self._slack_feat(engine)]).astype(np.float32)

    def build_global_state(
        self,
        engine: DESEngine,
        active_agent: Optional[str] = None,
        entity_id: int = 0,
        append_agent_id: bool = False,
    ) -> np.ndarray:
        """在全局 Critic 状态末尾（agent_id One-Hot 之前）追加 1 维 pc_window_slack_norm。"""
        base_no_id = super().build_global_state(  # type: ignore[misc]
            engine,
            active_agent=active_agent,
            entity_id=entity_id,
            append_agent_id=False,
        )
        if self.cfg.crane_billing_mode == "s_curve":
            s_global = np.concatenate([base_no_id, self._slack_feat(engine)]).astype(
                np.float32
            )
        else:
            s_global = base_no_id

        if not append_agent_id:
            return s_global

        one_hot = np.zeros(3, dtype=np.float32)
        if active_agent in self.AGENT_TO_IDX:
            one_hot[self.AGENT_TO_IDX[active_agent]] = 1.0
        return np.concatenate([s_global, one_hot]).astype(np.float32)


class StarvationDESEngine(StarvationCostMixin, DESEngine):
    """确定性 S 曲线断供归责引擎。"""

    def __init__(
        self,
        scenario: ScenarioConfig,
        cfg: EnvConfig,
        s_curve: Optional[np.ndarray] = None,
        s_curve_cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(scenario, cfg)
        self._init_starvation_state(s_curve=s_curve, s_curve_cache_dir=s_curve_cache_dir)


class StarvationStochasticDESEngine(StarvationCostMixin, StochasticDESEngine):
    """随机扰动（质检报废/交通延误/随机外单）+ S 曲线断供归责引擎。"""

    def __init__(
        self,
        scenario: ScenarioConfig,
        cfg: EnvConfig,
        perturbation: PerturbationConfig,
        s_curve: Optional[np.ndarray] = None,
        s_curve_cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(scenario, cfg, perturbation)
        self._init_starvation_state(s_curve=s_curve, s_curve_cache_dir=s_curve_cache_dir)


class StarvationObsBuilder(StarvationObsMixin, ObsBuilder):
    """确定性 S 曲线观测构建器。"""


class StarvationStochasticObsBuilder(StarvationObsMixin, StochasticObsBuilder):
    """随机扰动 + S 曲线观测构建器。"""


def apply_scale_aware_cfg(
    cfg: Optional[EnvConfig], scenario: Optional[ScenarioConfig]
) -> EnvConfig:
    """开启 scale_ref_cost 时按算例规模 N 动态定标 reference_core_cost 与观测归一化参考量。"""
    base_cfg = cfg if cfg is not None else EnvConfig()
    if not base_cfg.scale_ref_cost or scenario is None:
        return base_cfg
    n_items = max(1, int(scenario.n_items))
    c_ref_n = 10000.0 * (float(n_items) / 26.0)
    c_inv_ref_n = max(15.0, 0.6 * float(n_items))
    c_site_ref_n = max(4.0, float(scenario.initial_site_cap))
    s_ref_n = max(168.0, 0.17 * float(scenario.t_deadline))
    return replace(
        base_cfg,
        reference_core_cost=c_ref_n,
        c_inv_ref=c_inv_ref_n,
        c_site_max_ref=c_site_ref_n,
        s_ref=s_ref_n,
    )


class StarvationOMWEnv(OMWEnv):
    """确定性 S 曲线断供归责环境（零改动冻结 env/）。"""

    def __init__(
        self,
        scenario: Optional[ScenarioConfig] = None,
        cfg: Optional[EnvConfig] = None,
        s_curve: Optional[np.ndarray] = None,
        s_curve_cache_dir: Optional[Path] = None,
    ) -> None:
        eff_cfg = apply_scale_aware_cfg(cfg, scenario)
        super().__init__(scenario=scenario, cfg=eff_cfg)
        self.engine = StarvationDESEngine(
            self.scenario,
            self.cfg,
            s_curve=s_curve,
            s_curve_cache_dir=s_curve_cache_dir,
        )
        self.obs_builder = StarvationObsBuilder(self.cfg, self.masker)

    def _build_info(self, term_state: Dict[str, Any]) -> Dict[str, Any]:
        info = super()._build_info(term_state)
        info["reference_core_cost"] = float(self.cfg.reference_core_cost)
        return info


class StarvationStochasticOMWEnv(StochasticOMWEnv):
    """随机扰动 + S 曲线断供归责环境（零改动冻结 env/）。"""

    def __init__(
        self,
        scenario: Optional[ScenarioConfig] = None,
        cfg: Optional[EnvConfig] = None,
        perturbation: Optional[PerturbationConfig] = None,
        enable_transit_obs_ext: bool = False,
        s_curve: Optional[np.ndarray] = None,
        s_curve_cache_dir: Optional[Path] = None,
    ) -> None:
        eff_cfg = apply_scale_aware_cfg(cfg, scenario)
        super().__init__(
            scenario=scenario,
            cfg=eff_cfg,
            perturbation=perturbation,
            enable_transit_obs_ext=enable_transit_obs_ext,
        )
        self.engine = StarvationStochasticDESEngine(
            self.scenario,
            self.cfg,
            self.perturbation,
            s_curve=s_curve,
            s_curve_cache_dir=s_curve_cache_dir,
        )
        self.engine.set_rollback_callback(lambda: self.wait_locked["PA"].clear())
        self.masker = StochasticActionMasker(self.cfg, self.perturbation)
        self.obs_builder = StarvationStochasticObsBuilder(
            self.cfg,
            self.masker,
            enable_transit_obs_ext=self.enable_transit_obs_ext,
        )

    def _build_info(self, term_state: Dict[str, Any]) -> Dict[str, Any]:
        info = super()._build_info(term_state)
        info["reference_core_cost"] = float(self.cfg.reference_core_cost)
        return info
