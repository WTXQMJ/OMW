"""Observation builders and dimensionless normalization (Spec v3.1)."""

from typing import Dict, Optional
import numpy as np

from config.env_config import EnvConfig
from env.action_masker import ActionMasker
from env.des_engine import DESEngine
from env.state_arrays import (
    BED_BUSY,
    BED_EXT,
    BED_IDLE,
    STATUS_DONE,
    STATUS_FACTORY,
    STATUS_POOL,
    STATUS_SITE_BUF,
    STATUS_TRUCK_SITE,
    TRUCK_FACTORY,
    TRUCK_SITE,
)


class ObsBuilder:
    """Builds mode-B isolated local observations and 25/28-dim global Critic state."""

    AGENT_TO_IDX: Dict[str, int] = {"PA": 0, "TA": 1, "AA": 2}

    def __init__(self, cfg: EnvConfig, masker: ActionMasker) -> None:
        self.cfg = cfg
        self.masker = masker

    def build(self, agent_id: str, entity_id: int, engine: DESEngine) -> np.ndarray:
        """Build normalized local observation vector for the active agent."""
        if agent_id == "PA":
            return self.build_pa_obs(entity_id, engine)
        if agent_id == "TA":
            return self.build_ta_obs(engine)
        if agent_id == "AA":
            return self.build_aa_obs(engine)
        raise ValueError(f"Unknown agent_id: {agent_id}")

    def build_all(self, engine: DESEngine) -> Dict[str, np.ndarray]:
        """Build final local observations for all 3 agents at episode termination."""
        idle_beds = np.flatnonzero(engine.state.bed_state == BED_IDLE)
        bed_id = int(idle_beds[0]) if len(idle_beds) > 0 else 0
        return {
            "PA": self.build_pa_obs(bed_id, engine),
            "TA": self.build_ta_obs(engine),
            "AA": self.build_aa_obs(engine),
        }

    # =========================================================================
    # Shared Helper Computations
    # =========================================================================
    def _next_site_shrink_dt_norm(self, engine: DESEngine) -> float:
        st = engine.state
        for evt in engine._site_cap_sorted:
            if evt.timestamp > st.t_now + 1e-12 and evt.new_cap < st.site_cap_max:
                return float(np.clip((evt.timestamp - st.t_now) / self.cfg.h_lookahead, 0.0, 1.0))
        return 1.0

    def _site_buffer_free_ratio(self, engine: DESEngine) -> float:
        st = engine.state
        if st.site_cap_max <= 0:
            return 0.0
        ref = (
            engine.scenario.c_site_max_ref
            if engine.scenario.c_site_max_ref is not None
            else self.cfg.c_site_max_ref
        )
        denom = max(ref, 1.0)
        return float(np.clip(st.site_buffer_free() / denom, 0.0, 1.0))

    def _factory_inv_ratio(self, engine: DESEngine) -> float:
        ref = (
            engine.scenario.c_inv_ref
            if engine.scenario.c_inv_ref is not None
            else self.cfg.c_inv_ref
        )
        return float(np.clip(engine.state.count_factory_inventory() / max(ref, 1.0), 0.0, 1.0))

    # =========================================================================
    # PA Observation: 7 Context + K * 4 Slot Features (27-dim at K=5)
    # =========================================================================
    def _pa_context_and_slots(
        self, bed_id: int, engine: DESEngine
    ) -> tuple[np.ndarray, np.ndarray]:
        st = engine.state
        t_now = st.t_now

        busy_bed_ratio = float(np.sum(st.bed_state == BED_BUSY)) / float(st.m_beds)
        ext_bed_ratio = float(np.sum(st.bed_state == BED_EXT)) / float(st.m_beds)
        factory_inv_ratio = self._factory_inv_ratio(engine)
        pool_idx = np.flatnonzero(st.status == STATUS_POOL)
        pool_remain_ratio = float(len(pool_idx)) / float(max(st.n_items, 1))

        busy_beds = np.flatnonzero(st.bed_state == BED_BUSY)
        if len(busy_beds) > 0:
            min_rem = float(np.min(st.bed_free_t[busy_beds] - t_now))
            min_mold_release_dt = float(np.clip(min_rem / self.cfg.h_lookahead, 0.0, 1.0))
        else:
            min_mold_release_dt = 0.0

        dt_to_ext = self.masker.get_next_ext_window_dt(bed_id, engine)
        if np.isinf(dt_to_ext):
            next_ext_window_dt = 1.0
        else:
            next_ext_window_dt = float(np.clip(dt_to_ext / self.cfg.h_lookahead, 0.0, 1.0))

        if len(pool_idx) > 0:
            t_rem = (
                st.proc_time[pool_idx]
                + st.cure_time[pool_idx]
                + st.hoist_time[pool_idx]
                + self.cfg.t_transit
            )
            slacks = st.due_date[pool_idx] - t_now - t_rem
            pool_min_slack_norm = float(np.clip(np.min(slacks) / self.cfg.s_ref, -1.0, 1.0))
        else:
            pool_min_slack_norm = 1.0

        context = np.array(
            [
                busy_bed_ratio,
                ext_bed_ratio,
                factory_inv_ratio,
                pool_remain_ratio,
                min_mold_release_dt,
                next_ext_window_dt,
                pool_min_slack_norm,
            ],
            dtype=np.float32,
        )

        k_win = self.cfg.k_window
        slots = np.zeros((k_win, 4), dtype=np.float32)
        window = st.get_rolling_window(k_win)
        cur_mold = int(st.bed_mold[bed_id])

        for k, raw_id in enumerate(window):
            item_id = int(raw_id)
            if item_id == -1:
                continue
            m_type = int(st.mold_type[item_id])
            m_grp = int(st.mold_group[m_type])
            mold_match = 1.0 if cur_mold == m_type else 0.0
            setup_dt = 0.0 if mold_match == 1.0 else self.cfg.setup_time
            cure_dt = float(st.cure_time[item_id]) if self.cfg.cure_on_bed else 0.0
            total_dt = float(st.proc_time[item_id]) + cure_dt + setup_dt

            total_time_norm = float(np.clip(total_dt / self.cfg.t_cycle_ref, 0.0, 1.0))
            free_molds = int(st.mold_total[m_grp]) - int(st.mold_locked[m_grp])
            mold_free_ratio = float(
                np.clip(free_molds / float(max(int(st.mold_total[m_grp]), 1)), 0.0, 1.0)
            )
            t_rem_k = (
                float(st.proc_time[item_id])
                + float(st.cure_time[item_id])
                + float(st.hoist_time[item_id])
                + self.cfg.t_transit
            )
            slack_k = float(st.due_date[item_id]) - t_now - t_rem_k
            slot_slack_norm = float(np.clip(slack_k / self.cfg.s_ref, -1.0, 1.0))

            slots[k] = [total_time_norm, mold_match, mold_free_ratio, slot_slack_norm]

        return context, slots

    def build_pa_obs(self, bed_id: int, engine: DESEngine) -> np.ndarray:
        """Build flattened 7 + 4*K dimensional PA observation."""
        context, slots = self._pa_context_and_slots(bed_id, engine)
        return np.concatenate([context, slots.reshape(-1)]).astype(np.float32)

    # =========================================================================
    # TA Observation: Fixed 8-dim Vector
    # =========================================================================
    def build_ta_obs(self, engine: DESEngine) -> np.ndarray:
        """Build 8-dim local observation for Transport Agent."""
        st = engine.state
        avail_truck_ratio = float(np.sum(st.truck_state == TRUCK_FACTORY)) / float(st.v_total)
        _, urgent_load_ratio = st.preview_load("urgent")
        _, consol_load_ratio = st.preview_load("consol")
        factory_inv_ratio = self._factory_inv_ratio(engine)
        site_buffer_free_ratio = self._site_buffer_free_ratio(engine)

        urgent_idx, _ = st.classify_factory_ready()
        site_urgent_gap_ratio = float(
            np.clip(len(urgent_idx) / float(max(st.n_items, 1)), 0.0, 1.0)
        )
        site_buffer_shrink_dt = self._next_site_shrink_dt_norm(engine)

        if len(urgent_idx) > 0:
            t_rem = st.hoist_time[urgent_idx] + self.cfg.t_transit
            slacks = st.due_date[urgent_idx] - st.t_now - t_rem
            urgent_min_slack_norm = float(
                np.clip(np.min(slacks) / self.cfg.s_ref, -1.0, 1.0)
            )
        else:
            urgent_min_slack_norm = 1.0

        return np.array(
            [
                avail_truck_ratio,
                urgent_load_ratio,
                consol_load_ratio,
                factory_inv_ratio,
                site_buffer_free_ratio,
                site_urgent_gap_ratio,
                site_buffer_shrink_dt,
                urgent_min_slack_norm,
            ],
            dtype=np.float32,
        )

    # =========================================================================
    # AA Observation: Fixed 8-dim Vector
    # =========================================================================
    def build_aa_obs(self, engine: DESEngine) -> np.ndarray:
        """Build 8-dim local observation for Assembly Agent."""
        st = engine.state
        wait_truck_ratio = float(np.sum(st.truck_state == TRUCK_SITE)) / float(st.v_total)
        site_buffer_free_ratio = self._site_buffer_free_ratio(engine)

        best_jit = st.select_best_jit_item()
        if best_jit != -1:
            u_jit = float(st.compute_urgency(np.array([best_jit], dtype=np.int32))[0])
            jit_target_urgency = float(np.clip(u_jit, 0.0, 1.0))
        else:
            jit_target_urgency = 0.0

        best_buf = st.select_best_buf_item()
        if best_buf != -1:
            u_buf = float(st.compute_urgency(np.array([best_buf], dtype=np.int32))[0])
            buf_target_urgency = float(np.clip(u_buf, 0.0, 1.0))
        else:
            buf_target_urgency = 0.0

        dag_progress_ratio = float(np.sum(st.status == STATUS_DONE)) / float(max(st.n_items, 1))

        head_truck = st.get_head_site_truck()
        if head_truck != -1:
            wait_t = max(0.0, st.t_now - float(st.truck_arrive_t[head_truck]))
            head_truck_wait_norm = float(np.clip(wait_t / self.cfg.t_wait_ref, 0.0, 1.0))
        else:
            head_truck_wait_norm = 0.0

        site_buffer_shrink_dt = self._next_site_shrink_dt_norm(engine)

        site_items = np.flatnonzero(
            ((st.status == STATUS_TRUCK_SITE) | (st.status == STATUS_SITE_BUF))
            & (st.in_degree <= 1)
        )
        if len(site_items) > 0:
            slacks = st.due_date[site_items] - st.t_now - st.hoist_time[site_items]
            site_min_slack_norm = float(np.clip(np.min(slacks) / self.cfg.s_ref, -1.0, 1.0))
        else:
            site_min_slack_norm = 1.0

        return np.array(
            [
                wait_truck_ratio,
                site_buffer_free_ratio,
                jit_target_urgency,
                buf_target_urgency,
                dag_progress_ratio,
                head_truck_wait_norm,
                site_buffer_shrink_dt,
                site_min_slack_norm,
            ],
            dtype=np.float32,
        )

    # =========================================================================
    # Global Critic State: 25-dim (or 28-dim with active_agent_id one-hot)
    # =========================================================================
    def build_global_state(
        self,
        engine: DESEngine,
        active_agent: Optional[str] = None,
        entity_id: int = 0,
        append_agent_id: bool = False,
    ) -> np.ndarray:
        """Build deduplicated 25-dim (or 28-dim) global Critic state vector."""
        st = engine.state
        bed_id = entity_id if active_agent == "PA" else 0
        pa_ctx, pa_slots = self._pa_context_and_slots(bed_id, engine)

        window = st.get_rolling_window(self.cfg.k_window)
        valid_mask = window != -1
        if np.any(valid_mask):
            pa_slot_mean = np.mean(pa_slots[valid_mask], axis=0).astype(np.float32)
        else:
            pa_slot_mean = np.zeros(4, dtype=np.float32)

        ta_obs = self.build_ta_obs(engine)
        # Keep 7 dims from TA (excluding index 3: factory_inv_ratio already in PA context)
        ta_unique = np.array(
            [ta_obs[0], ta_obs[1], ta_obs[2], ta_obs[4], ta_obs[5], ta_obs[6], ta_obs[7]],
            dtype=np.float32,
        )

        aa_obs = self.build_aa_obs(engine)
        # Keep 5 unique dims from AA (excluding wait_truck_ratio, site_buffer_free_ratio, site_buffer_shrink_dt)
        aa_unique = np.array(
            [aa_obs[2], aa_obs[3], aa_obs[4], aa_obs[5], aa_obs[7]],
            dtype=np.float32,
        )

        if st.crane_busy:
            crane_rem_dt = float(
                np.clip((st.crane_free_t - st.t_now) / self.cfg.h_lookahead, 0.0, 1.0)
            )
        else:
            crane_rem_dt = 0.0

        ext_beds = np.flatnonzero(st.bed_state == BED_EXT)
        if len(ext_beds) > 0:
            min_ext_rem = float(np.min(st.bed_free_t[ext_beds] - st.t_now))
            ext_window_rem_dt = float(
                np.clip(min_ext_rem / self.cfg.h_lookahead, 0.0, 1.0)
            )
        else:
            ext_window_rem_dt = 0.0

        s_global = np.concatenate(
            [
                pa_ctx,
                pa_slot_mean,
                ta_unique,
                aa_unique,
                np.array([crane_rem_dt, ext_window_rem_dt], dtype=np.float32),
            ]
        ).astype(np.float32)

        if not append_agent_id:
            return s_global

        one_hot = np.zeros(3, dtype=np.float32)
        if active_agent in self.AGENT_TO_IDX:
            one_hot[self.AGENT_TO_IDX[active_agent]] = 1.0
        return np.concatenate([s_global, one_hot]).astype(np.float32)
