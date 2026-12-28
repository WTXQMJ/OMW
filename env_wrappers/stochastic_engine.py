"""无侵入随机扰动物理引擎与观测扩展层：子类继承冻结 env/ 内核，实现三方质检回拨、交通波动与 Mode B 随机外单。"""

from dataclasses import replace
import math
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from config.env_config import EnvConfig
from config.perturbation_schema import PerturbationConfig
from config.scenario_schema import ExtWindowSpec, ScenarioConfig
from env.action_masker import ActionMasker
from env.des_engine import (
    DESEngine,
    EV_AA_CRANE_READY,
    EV_AA_TRUCK_ARRIVE,
    EV_PA_BED_READY,
    EV_PA_CURE_READY,
    EV_TA_TRUCK_RETURN,
    EventTuple,
    PRIO_ARRIVE,
    PRIO_RELEASE,
)
from env.obs_builder import ObsBuilder
from env.omw_env import OMWEnv
from env.state_arrays import (
    BED_IDLE,
    CRANE_BUF,
    CRANE_JIT,
    CRANE_NONE,
    CRANE_UNLOAD,
    STATUS_DONE,
    STATUS_FACTORY,
    STATUS_POOL,
    STATUS_SITE_BUF,
    STATUS_TRANSIT,
    STATUS_TRUCK_SITE,
    TRUCK_FACTORY,
    TRUCK_SITE,
    TRUCK_TRANSIT,
)


class StochasticActionMasker(ActionMasker):
    """随机外单防泄露掩码器：Mode B 随机外单开启时严禁预知未来外部窗口到达时刻。"""

    def __init__(
        self, cfg: EnvConfig, perturbation: PerturbationConfig
    ) -> None:
        super().__init__(cfg)
        self.perturbation = perturbation

    def get_next_ext_window_dt(self, bed_id: int, engine: DESEngine) -> float:
        """Mode B 随机外单开启时返回 +inf（使观测 next_ext_window_dt 恒置 1.0 且掩码不剧透）。"""
        if self.perturbation.ext_order_stochastic:
            return float("inf")
        return super().get_next_ext_window_dt(bed_id, engine)


class StochasticDESEngine(DESEngine):
    """支持三方独立质检原地回拨、在途交通波动与 Mode B 随机外单的 DES 子类引擎。"""

    def __init__(
        self,
        scenario: ScenarioConfig,
        cfg: EnvConfig,
        perturbation: PerturbationConfig,
    ) -> None:
        super().__init__(scenario, cfg)
        self.perturbation = perturbation
        self._base_ext_windows_sorted = list(self._ext_windows_sorted)
        self.rework_counts = np.zeros(self.state.n_items, dtype=np.int32)
        self.total_rework_count: int = 0
        self.qc_rework_by_stage: Dict[str, int] = {"PA": 0, "TA": 0, "AA": 0}
        # 仅记录标称到达时间（t_depart + nominal_t_transit），严禁存储或暴露真实堵车到达时刻
        self.truck_nominal_eta = np.zeros(self.state.v_total, dtype=np.float64)
        self._on_rollback_cb: Optional[Callable[[], None]] = None

    def set_rollback_callback(self, cb: Optional[Callable[[], None]]) -> None:
        """注册任意质检回池触发时的即时唤醒回调（用于立即清除 wait_locked['PA']）。"""
        self._on_rollback_cb = cb

    def _nominal_t_transit(self) -> float:
        """返回标称在途时长 Nominal ETA 基准（小时）。"""
        if self.perturbation.t_transit_mean is not None:
            return float(self.perturbation.t_transit_mean)
        return float(self.cfg.t_transit)

    def _sample_transit_duration(self) -> float:
        """仅使用 self.np_random 抽样实际在途时长（支持对数正态/截断正态 + 偶发拥堵长尾）。"""
        mu = self._nominal_t_transit()
        if mu <= 0.0 and not self.perturbation.has_transit_stoch:
            return 0.0

        std = float(self.perturbation.t_transit_std)
        if std > 0.0 and mu > 0.0:
            if self.perturbation.transit_dist == "lognormal":
                sigma_ln = math.sqrt(math.log(1.0 + (std / mu) ** 2))
                mu_ln = math.log(mu) - 0.5 * sigma_ln * sigma_ln
                t_val = float(self.np_random.lognormal(mean=mu_ln, sigma=sigma_ln))
            else:
                t_val = float(max(0.1 * mu, self.np_random.normal(loc=mu, scale=std)))
        else:
            t_val = mu

        if (
            self.perturbation.congestion_prob > 0.0
            and self.perturbation.congestion_delay_mean > 0.0
            and self.np_random.random() < float(self.perturbation.congestion_prob)
        ):
            delay = float(
                self.np_random.normal(
                    loc=float(self.perturbation.congestion_delay_mean),
                    scale=float(self.perturbation.congestion_delay_std),
                )
            )
            t_val += max(0.0, delay)

        upper = max(
            mu * float(self.perturbation.t_transit_max_mult),
            mu + 4.0 * float(self.perturbation.congestion_delay_mean) + 1.0,
        )
        return float(np.clip(t_val, 0.0, upper))

    def _generate_stochastic_ext_windows(self) -> List[ExtWindowSpec]:
        """使用环境私有 self.np_random 生成本回合 Mode B 随机外部订单台位占用窗口。"""
        rate = float(self.perturbation.ext_arrival_rate)
        dur_mean = float(self.perturbation.ext_duration_mean)
        dur_std = float(self.perturbation.ext_duration_std)
        max_wins = int(self.perturbation.ext_max_windows_per_bed)
        if rate <= 0.0 or dur_mean <= 0.0 or max_wins <= 0:
            return []

        horizon = self._effective_max_time() * 0.90
        sampled: List[ExtWindowSpec] = []
        for bed_id in range(self.state.m_beds):
            t_cursor = 0.0
            for _ in range(max_wins):
                gap = float(self.np_random.exponential(scale=1.0 / rate))
                t_start = t_cursor + gap
                if t_start >= horizon:
                    break
                dur = float(
                    np.clip(
                        self.np_random.normal(loc=dur_mean, scale=dur_std),
                        1.0,
                        48.0,
                    )
                )
                t_end = min(horizon, t_start + dur)
                if t_end <= t_start + 1e-6:
                    break
                sampled.append(
                    ExtWindowSpec(bed_id=bed_id, t_start=t_start, t_end=t_end)
                )
                t_cursor = t_end + 1.0
        sampled.sort(key=lambda w: (w.t_start, w.bed_id))
        return sampled

    def reset(self, np_random: np.random.Generator) -> None:
        """重置随机扰动计数器、标称 ETA 缓存与（可选）随机外部订单窗口。"""
        self.np_random = np_random
        self.rework_counts = np.zeros(self.state.n_items, dtype=np.int32)
        self.total_rework_count = 0
        self.qc_rework_by_stage = {"PA": 0, "TA": 0, "AA": 0}
        self.truck_nominal_eta = np.zeros(self.state.v_total, dtype=np.float64)

        if self.perturbation.ext_order_stochastic:
            self._ext_windows_sorted = self._generate_stochastic_ext_windows()
        else:
            self._ext_windows_sorted = list(self._base_ext_windows_sorted)

        super().reset(np_random)

    def _can_fail_qc(self, item_id: int, prob: float) -> bool:
        """按质检失效率与单件最大返工熔断上限（max_rework_per_item）抽样判定是否报废。"""
        if prob <= 0.0:
            return False
        if int(self.rework_counts[item_id]) >= int(self.perturbation.max_rework_per_item):
            return False
        return bool(self.np_random.random() < float(prob))

    def _rollback_item_to_pool(self, item_id: int, stage: str) -> None:
        """原地原子回拨构件至 STATUS_POOL 并立即触发 PA 唤醒回调，不新增第 8 项费用。"""
        st = self.state
        st.status[item_id] = STATUS_POOL
        st.is_cured[item_id] = False
        st.truck_id[item_id] = -1
        self.rework_counts[item_id] += 1
        self.total_rework_count += 1
        self.qc_rework_by_stage[stage] += 1
        if self._on_rollback_cb is not None:
            self._on_rollback_cb()

    def apply_action(self, agent_id: str, entity_id: int, action: int) -> float:
        """覆写 TA 装车交接刻 p_qc_ta 质检与随机在途时长抽样，其余委托冻结父类。"""
        if action == 0 or agent_id != "TA":
            return super().apply_action(agent_id, entity_id, action)

        st = self.state
        mode = "urgent" if action == 1 else "consol"
        items, _ = st.preview_load(mode)
        assert len(items) > 0, f"TA action {action} produced empty batch"

        # TA 装车交接刻独立质检抽样
        survivors: List[int] = []
        p_ta = float(self.perturbation.p_qc_ta)
        for item_id in items:
            if self._can_fail_qc(int(item_id), p_ta):
                self._rollback_item_to_pool(int(item_id), "TA")
            else:
                survivors.append(int(item_id))

        # 整批全报废：取消本次发车，货车留厂 TRUCK_FACTORY，不扣空趟 C_trip
        if len(survivors) == 0:
            if self.cfg.enable_invariants:
                st.check_invariants()
            return 0.0

        avail_trucks = np.flatnonzero(st.truck_state == TRUCK_FACTORY)
        assert len(avail_trucks) > 0, "No available truck for TA dispatch"

        # 防死锁：工厂仅剩最后 1 辆车时，若装车质检把所有 in_degree==0 构件报废，取消发车（存活件留厂，不扣 C_trip）
        if len(avail_trucks) == 1 and not any(
            int(st.in_degree[i]) == 0 for i in survivors
        ):
            if self.cfg.enable_invariants:
                st.check_invariants()
            return 0.0

        truck_v = int(avail_trucks[0])

        st.truck_state[truck_v] = TRUCK_TRANSIT
        arr = np.asarray(survivors, dtype=np.int32)
        st.status[arr] = STATUS_TRANSIT
        st.truck_id[arr] = truck_v

        inst_cost = float(self.cfg.c_trip)
        self.cost_breakdown["trip"] += inst_cost
        self.total_trips += 1
        self.total_cost += inst_cost

        # 观测层仅可见 Nominal ETA；FEL 事件按真实随机抽样时长推进
        self.truck_nominal_eta[truck_v] = st.t_now + self._nominal_t_transit()
        actual_dt = self._sample_transit_duration()
        self.push_event(st.t_now + actual_dt, PRIO_ARRIVE, EV_AA_TRUCK_ARRIVE, truck_v)

        if self.cfg.enable_invariants:
            st.check_invariants()
        return inst_cost

    def handle_event(self, ev: EventTuple) -> None:
        """覆写 PA 脱模质检、AA 抵场质检（全废空车返厂）与空车随机返程时长。"""
        _, _, _, ev_type, entity_id = ev
        st = self.state

        if ev_type == EV_PA_BED_READY:
            bed_id = entity_id
            item_id = int(st.bed_item[bed_id])
            m_grp = int(st.mold_group[st.mold_type[item_id]])

            st.bed_state[bed_id] = BED_IDLE
            st.bed_item[bed_id] = -1
            st.bed_free_t[bed_id] = 0.0
            st.mold_locked[m_grp] -= 1

            if self._can_fail_qc(item_id, float(self.perturbation.p_qc_pa)):
                self._rollback_item_to_pool(item_id, "PA")
            else:
                st.status[item_id] = STATUS_FACTORY
                if not self.cfg.cure_on_bed and float(st.cure_time[item_id]) > 0.0:
                    st.is_cured[item_id] = False
                    self.push_event(
                        st.t_now + float(st.cure_time[item_id]),
                        PRIO_RELEASE,
                        EV_PA_CURE_READY,
                        item_id,
                    )
                else:
                    st.is_cured[item_id] = True

            if self.cfg.enable_invariants:
                st.check_invariants()
            return

        if ev_type == EV_AA_TRUCK_ARRIVE:
            truck_v = entity_id
            self.truck_nominal_eta[truck_v] = 0.0
            on_truck = np.flatnonzero(
                (st.status == STATUS_TRANSIT) & (st.truck_id == truck_v)
            )
            kept: List[int] = []
            failed_ready: List[int] = []
            p_aa = float(self.perturbation.p_qc_aa)
            for idx in on_truck:
                item_i = int(idx)
                if self._can_fail_qc(item_i, p_aa):
                    if int(st.in_degree[item_i]) == 0:
                        failed_ready.append(item_i)
                    else:
                        self._rollback_item_to_pool(item_i, "AA")
                else:
                    kept.append(item_i)

            # 防死锁保底：若全车队均已抵场且工地无任何可吊构件，保留本车至少 1 块 in_degree==0 构件避免全车卡死
            other_trucks_avail = int(np.sum(st.truck_state == TRUCK_FACTORY)) + max(
                0, int(np.sum(st.truck_state == TRUCK_TRANSIT)) - 1
            )
            site_has_ready = (
                st.select_best_jit_item() != -1 or st.select_best_buf_item() != -1
            )
            kept_has_ready = any(int(st.in_degree[i]) == 0 for i in kept)
            if (
                failed_ready
                and other_trucks_avail == 0
                and not site_has_ready
                and not kept_has_ready
                and len(kept) > 0
            ):
                kept.append(failed_ready.pop(0))
            for item_i in failed_ready:
                self._rollback_item_to_pool(item_i, "AA")

            kept_arr = np.asarray(kept, dtype=np.int32)

            if len(kept_arr) > 0:
                st.status[kept_arr] = STATUS_TRUCK_SITE
                st.truck_state[truck_v] = TRUCK_SITE
                st.truck_arrive_t[truck_v] = st.t_now
                if not st.crane_activated:
                    st.crane_activated = True
            else:
                # 整车全报废：空车按当前在途时长模型返厂
                ret_dt = self._sample_transit_duration()
                if ret_dt <= 0.0 and self._nominal_t_transit() <= 0.0:
                    st.truck_state[truck_v] = TRUCK_FACTORY
                    st.truck_arrive_t[truck_v] = 0.0
                else:
                    st.truck_state[truck_v] = TRUCK_TRANSIT
                    self.truck_nominal_eta[truck_v] = st.t_now + self._nominal_t_transit()
                    self.push_event(
                        st.t_now + ret_dt,
                        PRIO_RELEASE,
                        EV_TA_TRUCK_RETURN,
                        truck_v,
                    )

            if self.cfg.enable_invariants:
                st.check_invariants()
            return

        if ev_type == EV_AA_CRANE_READY:
            item_id = entity_id
            task_type = st.crane_task_type
            st.crane_busy = False
            st.crane_free_t = 0.0
            st.crane_target_item = -1
            st.crane_task_type = CRANE_NONE

            old_truck = int(st.truck_id[item_id])
            if task_type in (CRANE_JIT, CRANE_BUF):
                st.status[item_id] = STATUS_DONE
                st.truck_id[item_id] = -1
                children = st.dag_children[item_id]
                if len(children) > 0:
                    st.in_degree[children] -= 1
            elif task_type == CRANE_UNLOAD:
                st.status[item_id] = STATUS_SITE_BUF
                st.truck_id[item_id] = -1
                # 若吊机卸车在途期间恰好触发工地堆场缩容，激活“只出不进”过渡标记防误报溢出
                if int(np.sum(st.status == STATUS_SITE_BUF)) > st.site_cap_max:
                    st.allow_shrink_overcap = True

            if st.allow_shrink_overcap:
                if int(np.sum(st.status == STATUS_SITE_BUF)) <= st.site_cap_max:
                    st.allow_shrink_overcap = False

            if old_truck != -1:
                rem = int(
                    np.sum(
                        (st.status == STATUS_TRUCK_SITE) & (st.truck_id == old_truck)
                    )
                )
                if rem == 0:
                    st.truck_state[old_truck] = TRUCK_TRANSIT
                    self.truck_nominal_eta[old_truck] = (
                        st.t_now + self._nominal_t_transit()
                    )
                    ret_dt = self._sample_transit_duration()
                    self.push_event(
                        st.t_now + ret_dt,
                        PRIO_RELEASE,
                        EV_TA_TRUCK_RETURN,
                        old_truck,
                    )

            if self.cfg.enable_invariants:
                st.check_invariants()
            return

        if ev_type == EV_TA_TRUCK_RETURN:
            self.truck_nominal_eta[entity_id] = 0.0

        super().handle_event(ev)


class StochasticObsBuilder(ObsBuilder):
    """防泄露随机观测构建器：可选开启在途扩展特征（TA 8->11, AA 8->9, Critic 25->29 / 28->32）。"""

    def __init__(
        self,
        cfg: EnvConfig,
        masker: ActionMasker,
        enable_transit_obs_ext: bool = False,
    ) -> None:
        super().__init__(cfg, masker)
        self.enable_transit_obs_ext = bool(enable_transit_obs_ext)

    def _compute_transit_ext_features(self, engine: DESEngine) -> np.ndarray:
        """计算 4 维严格防泄露的在途与 Nominal ETA 扩展特征，值域 [0.0, 1.0]。"""
        st = engine.state
        v_tot = float(max(1, st.v_total))
        transit_trucks = np.flatnonzero(st.truck_state == TRUCK_TRANSIT)
        transit_truck_ratio = float(len(transit_trucks)) / v_tot
        site_truck_ratio = float(np.sum(st.truck_state == TRUCK_SITE)) / v_tot

        nominal_etas = getattr(engine, "truck_nominal_eta", None)
        if len(transit_trucks) > 0 and nominal_etas is not None:
            rem_all = np.maximum(0.0, nominal_etas[transit_trucks] - st.t_now)
            min_nominal_eta_norm = float(
                np.clip(np.min(rem_all) / max(1e-6, self.cfg.h_lookahead), 0.0, 1.0)
            )
        else:
            min_nominal_eta_norm = 1.0

        # 仅统计载有 STATUS_TRANSIT 构件、正驶向工地的货车最快 Nominal ETA
        inbound_items = np.flatnonzero(st.status == STATUS_TRANSIT)
        if len(inbound_items) > 0 and nominal_etas is not None:
            inbound_trucks = np.unique(st.truck_id[inbound_items])
            inbound_trucks = inbound_trucks[inbound_trucks >= 0]
            if len(inbound_trucks) > 0:
                rem_in = np.maximum(0.0, nominal_etas[inbound_trucks] - st.t_now)
                min_inbound_eta_norm = float(
                    np.clip(np.min(rem_in) / max(1e-6, self.cfg.h_lookahead), 0.0, 1.0)
                )
            else:
                min_inbound_eta_norm = 1.0
        else:
            min_inbound_eta_norm = 1.0

        return np.array(
            [
                transit_truck_ratio,
                site_truck_ratio,
                min_nominal_eta_norm,
                min_inbound_eta_norm,
            ],
            dtype=np.float32,
        )

    def build_ta_obs(self, engine: DESEngine) -> np.ndarray:
        base = super().build_ta_obs(engine)
        if not self.enable_transit_obs_ext:
            return base
        ext = self._compute_transit_ext_features(engine)
        return np.concatenate([base, ext[:3]]).astype(np.float32)

    def build_aa_obs(self, engine: DESEngine) -> np.ndarray:
        base = super().build_aa_obs(engine)
        if not self.enable_transit_obs_ext:
            return base
        ext = self._compute_transit_ext_features(engine)
        return np.concatenate([base, ext[3:4]]).astype(np.float32)

    def build_global_state(
        self,
        engine: DESEngine,
        active_agent: Optional[str] = None,
        entity_id: int = 0,
        append_agent_id: bool = False,
    ) -> np.ndarray:
        """构建 25/28 维或扩展 29/32 维全局状态（扩展 4 维插在 agent_id One-Hot 之前）。"""
        base_25 = super().build_global_state(
            engine,
            active_agent=active_agent,
            entity_id=entity_id,
            append_agent_id=False,
        )
        if self.enable_transit_obs_ext:
            ext_4 = self._compute_transit_ext_features(engine)
            s_global = np.concatenate([base_25, ext_4]).astype(np.float32)
        else:
            s_global = base_25

        if not append_agent_id:
            return s_global

        one_hot = np.zeros(3, dtype=np.float32)
        if active_agent in self.AGENT_TO_IDX:
            one_hot[self.AGENT_TO_IDX[active_agent]] = 1.0
        return np.concatenate([s_global, one_hot]).astype(np.float32)


class StochasticOMWEnv(OMWEnv):
    """无侵入随机扰动 OMW 环境：挂载随机物理引擎、防泄露掩码/观测构建器与报废即时唤醒钩子。"""

    def __init__(
        self,
        scenario: Optional[ScenarioConfig] = None,
        cfg: Optional[EnvConfig] = None,
        perturbation: Optional[PerturbationConfig] = None,
        enable_transit_obs_ext: bool = False,
    ) -> None:
        self.perturbation = (
            perturbation if perturbation is not None else PerturbationConfig()
        )
        self.enable_transit_obs_ext = bool(enable_transit_obs_ext)

        # 若扰动配置指定了标称 t_transit_mean，同步写入 cfg.t_transit 供松弛度计算使用
        eff_cfg = cfg if cfg is not None else EnvConfig()
        if self.perturbation.t_transit_mean is not None:
            eff_cfg = replace(eff_cfg, t_transit=float(self.perturbation.t_transit_mean))

        super().__init__(scenario=scenario, cfg=eff_cfg)

        # 替换为随机扰动子类引擎、防泄露掩码器与观测构建器（100% 保持 env/ 零改动）
        self.engine = StochasticDESEngine(self.scenario, self.cfg, self.perturbation)
        self.engine.set_rollback_callback(lambda: self.wait_locked["PA"].clear())
        self.masker = StochasticActionMasker(self.cfg, self.perturbation)
        self.obs_builder = StochasticObsBuilder(
            self.cfg,
            self.masker,
            enable_transit_obs_ext=self.enable_transit_obs_ext,
        )

    def _advance_until_decision(self):
        """推进离散事件；若 FEL 耗尽时触发 AA 伪死锁或全车队环形卡死，自动解锁或紧急退运 1 车。"""
        from env.des_engine import DeadlockError

        try:
            return super()._advance_until_decision()
        except DeadlockError:
            if not self.engine.fel:
                # 情况 1：AA 因历史 Wait 被锁但实际仍有合法作业
                if self.wait_locked.get("AA", False):
                    aa_mask = self.masker.get_aa_mask(
                        self.engine, fel_empty=True, soft_mask=self.soft_mask_on
                    )
                    if np.any(aa_mask[1:] == 1):
                        self.wait_locked["AA"] = False
                        return super()._advance_until_decision()

                # 情况 2：全车队停在工地且车上/堆场均无 in_degree==0 构件、堆场已满（环形等待死锁）
                # 物理自愈：将工地滞留最久的 1 辆车原车退运回厂（构件退回 FACTORY，扣 1 次 C_trip，车辆返厂）
                st = self.engine.state
                site_trucks = np.flatnonzero(st.truck_state == TRUCK_SITE)
                if (
                    len(site_trucks) > 0
                    and int(np.sum(st.truck_state == TRUCK_FACTORY)) == 0
                    and int(np.sum(st.truck_state == TRUCK_TRANSIT)) == 0
                ):
                    oldest_v = int(site_trucks[int(np.argmin(st.truck_arrive_t[site_trucks]))])
                    on_truck = np.flatnonzero(
                        (st.status == STATUS_TRUCK_SITE) & (st.truck_id == oldest_v)
                    )
                    if len(on_truck) > 0:
                        st.status[on_truck] = STATUS_FACTORY
                        st.is_cured[on_truck] = True
                        st.truck_id[on_truck] = -1
                    ret_dt = self.engine._sample_transit_duration()
                    if ret_dt <= 0.0 and self.engine._nominal_t_transit() <= 0.0:
                        st.truck_state[oldest_v] = TRUCK_FACTORY
                        st.truck_arrive_t[oldest_v] = 0.0
                    else:
                        st.truck_state[oldest_v] = TRUCK_TRANSIT
                        self.engine.truck_nominal_eta[oldest_v] = (
                            st.t_now + self.engine._nominal_t_transit()
                        )
                        self.engine.push_event(
                            st.t_now + ret_dt,
                            PRIO_RELEASE,
                            EV_TA_TRUCK_RETURN,
                            oldest_v,
                        )
                    self.engine.cost_breakdown["trip"] += float(self.cfg.c_trip)
                    self.engine.total_trips += 1
                    self.engine.total_cost += float(self.cfg.c_trip)
                    self.wait_locked["TA"] = False
                    self.wait_locked["AA"] = False
                    if self.cfg.enable_invariants:
                        st.check_invariants()
                    return super()._advance_until_decision()
            raise

    def _build_info(self, term_state: Dict[str, Any]) -> Dict[str, Any]:
        info = super()._build_info(term_state)
        info["rework_count"] = int(self.engine.total_rework_count)
        info["qc_rework_by_stage"] = dict(self.engine.qc_rework_by_stage)
        info["perturbation_name"] = self.perturbation.name
        return info


def make_omw_env(
    scenario: Optional[ScenarioConfig] = None,
    cfg: Optional[EnvConfig] = None,
    perturbation: Optional[PerturbationConfig] = None,
    enable_transit_obs_ext: bool = False,
    s_curve_cache_dir: Optional[Any] = None,
) -> OMWEnv:
    """统一底层环境工厂：按 crane_billing_mode 与扰动配置装配冻结 OMWEnv / 随机 / S 曲线引擎。"""
    eff_cfg = cfg if cfg is not None else EnvConfig()
    is_det = (perturbation is None or perturbation.is_deterministic) and not enable_transit_obs_ext

    if eff_cfg.crane_billing_mode == "s_curve":
        from env_wrappers.starvation_engine import (
            StarvationOMWEnv,
            StarvationStochasticOMWEnv,
        )

        if is_det:
            return StarvationOMWEnv(
                scenario=scenario,
                cfg=eff_cfg,
                s_curve_cache_dir=s_curve_cache_dir,
            )
        return StarvationStochasticOMWEnv(
            scenario=scenario,
            cfg=eff_cfg,
            perturbation=perturbation,
            enable_transit_obs_ext=enable_transit_obs_ext,
            s_curve_cache_dir=s_curve_cache_dir,
        )

    if is_det:
        return OMWEnv(scenario=scenario, cfg=eff_cfg)
    return StochasticOMWEnv(
        scenario=scenario,
        cfg=eff_cfg,
        perturbation=perturbation,
        enable_transit_obs_ext=enable_transit_obs_ext,
    )
