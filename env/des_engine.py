"""Discrete-Event Simulation (DES) engine, 5-tuple FEL heap, and cost ledger."""

import heapq
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig
from env.state_arrays import (
    BED_BUSY,
    BED_EXT,
    BED_IDLE,
    CRANE_BUF,
    CRANE_JIT,
    CRANE_NONE,
    CRANE_UNLOAD,
    STATUS_DONE,
    STATUS_FACTORY,
    STATUS_POOL,
    STATUS_PROD,
    STATUS_SITE_BUF,
    STATUS_TRANSIT,
    STATUS_TRUCK_SITE,
    TRUCK_FACTORY,
    TRUCK_SITE,
    TRUCK_TRANSIT,
    StateArrays,
)


# Event priorities for deterministic same-timestamp resolution (Spec v4.0 Section 3.1)
PRIO_BOUNDARY: int = 1
PRIO_RELEASE: int = 2
PRIO_ARRIVE: int = 3

# Event type identifiers
EV_EXT_START: str = "PA_EXT_WINDOW_START"
EV_EXT_END: str = "PA_EXT_WINDOW_END"
EV_SITE_CAP_CHANGE: str = "SITE_CAP_CHANGE"
EV_PA_BED_READY: str = "PA_BED_READY"
EV_PA_CURE_READY: str = "PA_CURE_READY"
EV_AA_CRANE_READY: str = "AA_CRANE_READY"
EV_TA_TRUCK_RETURN: str = "TA_TRUCK_RETURN"
EV_AA_TRUCK_ARRIVE: str = "AA_TRUCK_ARRIVE"

EventTuple = Tuple[float, int, int, str, int]


class DeadlockError(RuntimeError):
    """Raised when FEL is empty while unfinished items have no legal progression."""


class DESEngine:
    """Pure white-box discrete-event simulation engine backed by SoA arrays."""

    def __init__(self, scenario: ScenarioConfig, cfg: EnvConfig) -> None:
        self.scenario = scenario
        self.cfg = cfg
        self.state = StateArrays.from_scenario(scenario, cfg)

        self.fel: List[EventTuple] = []
        self._seq_id: int = 0
        self.np_random: np.random.Generator = np.random.default_rng(0)

        self.cost_breakdown: Dict[str, float] = {}
        self.trunc_fail_penalty: float = 0.0
        self.total_cost: float = 0.0
        self.jit_hoist_count: int = 0
        self.buf_hoist_count: int = 0
        self.mold_switch_count: int = 0
        self.total_trips: int = 0
        self.trace_log: List[Dict[str, Any]] = []

        self._ext_windows_sorted = sorted(
            scenario.ext_windows, key=lambda w: (w.t_start, w.bed_id)
        )
        self._site_cap_sorted = sorted(
            scenario.site_cap_schedule, key=lambda s: s.timestamp
        )

    def push_event(
        self, timestamp: float, priority: int, event_type: str, entity_id: int
    ) -> None:
        """Push a deterministic 5-tuple event into the global FEL min-heap."""
        self._seq_id += 1
        heapq.heappush(
            self.fel, (float(timestamp), priority, self._seq_id, event_type, int(entity_id))
        )

    def pop_all_at(self, timestamp: float) -> List[EventTuple]:
        """Pop all events scheduled at the given timestamp in priority/seq order."""
        events: List[EventTuple] = []
        while self.fel and self.fel[0][0] <= timestamp + 1e-12:
            events.append(heapq.heappop(self.fel))
        return events

    def reset(self, np_random: np.random.Generator) -> None:
        """Reset simulation state, FEL, cost ledger, and boundary schedules."""
        self.np_random = np_random
        self.state.reset()
        self.fel.clear()
        self._seq_id = 0

        self.cost_breakdown = {
            "setup": 0.0,
            "trip": 0.0,
            "hold": 0.0,
            "demurrage": 0.0,
            "site_occ": 0.0,
            "crane_idle": 0.0,
            "deadline": 0.0,
        }
        self.trunc_fail_penalty = 0.0
        self.total_cost = 0.0
        self.jit_hoist_count = 0
        self.buf_hoist_count = 0
        self.mold_switch_count = 0
        self.total_trips = 0
        self.trace_log.clear()

        for win_idx, win in enumerate(self._ext_windows_sorted):
            if win.t_start <= 0.0:
                self.state.bed_state[win.bed_id] = BED_EXT
                self.state.bed_free_t[win.bed_id] = win.t_end
            else:
                self.push_event(win.t_start, PRIO_BOUNDARY, EV_EXT_START, win_idx)
            self.push_event(win.t_end, PRIO_BOUNDARY, EV_EXT_END, win_idx)

        for evt_idx, evt in enumerate(self._site_cap_sorted):
            if evt.timestamp <= 0.0:
                self.state.site_cap_max = evt.new_cap
            else:
                self.push_event(evt.timestamp, PRIO_BOUNDARY, EV_SITE_CAP_CHANGE, evt_idx)

        if self.cfg.enable_invariants:
            self.state.check_invariants()

    # =========================================================================
    # Action Execution (Spec v4.0 Section 4.1)
    # =========================================================================
    def apply_action(self, agent_id: str, entity_id: int, action: int) -> float:
        """Apply a non-wait atomic action to SoA state and return instantaneous cost."""
        if action == 0:
            return 0.0

        inst_cost = 0.0
        st = self.state

        if agent_id == "PA":
            bed_id = entity_id
            window = st.get_rolling_window()
            item_id = int(window[action - 1])
            assert item_id != -1 and st.status[item_id] == STATUS_POOL, (
                f"Invalid PA item selection: slot={action}, item={item_id}"
            )
            m_type = int(st.mold_type[item_id])
            m_grp = int(st.mold_group[m_type])

            if int(st.bed_mold[bed_id]) != m_type:
                setup_dt = self.cfg.setup_time
                inst_cost = self.cfg.c_setup
                self.cost_breakdown["setup"] += inst_cost
                self.mold_switch_count += 1
                self.total_cost += inst_cost
                st.bed_mold[bed_id] = m_type
            else:
                setup_dt = 0.0

            st.status[item_id] = STATUS_PROD
            st.bed_state[bed_id] = BED_BUSY
            st.bed_item[bed_id] = item_id
            st.mold_locked[m_grp] += 1

            cure_dt = float(st.cure_time[item_id]) if self.cfg.cure_on_bed else 0.0
            finish_t = st.t_now + setup_dt + float(st.proc_time[item_id]) + cure_dt
            st.bed_free_t[bed_id] = finish_t
            self.push_event(finish_t, PRIO_RELEASE, EV_PA_BED_READY, bed_id)

        elif agent_id == "TA":
            mode = "urgent" if action == 1 else "consol"
            items, _ = st.preview_load(mode)
            assert len(items) > 0, f"TA action {action} produced empty batch"

            avail_trucks = np.flatnonzero(st.truck_state == TRUCK_FACTORY)
            assert len(avail_trucks) > 0, "No available truck for TA dispatch"
            truck_v = int(avail_trucks[0])

            st.truck_state[truck_v] = TRUCK_TRANSIT
            arr = np.asarray(items, dtype=np.int32)
            st.status[arr] = STATUS_TRANSIT
            st.truck_id[arr] = truck_v

            inst_cost = self.cfg.c_trip
            self.cost_breakdown["trip"] += inst_cost
            self.total_trips += 1
            self.total_cost += inst_cost

            arrive_t = st.t_now + self.cfg.t_transit
            self.push_event(arrive_t, PRIO_ARRIVE, EV_AA_TRUCK_ARRIVE, truck_v)

        elif agent_id == "AA":
            if action == 1:
                item_id = st.select_best_jit_item()
                assert item_id != -1, "No legal JIT item on site trucks"
                st.crane_task_type = CRANE_JIT
                self.jit_hoist_count += 1
                duration = float(st.hoist_time[item_id])
            elif action == 2:
                item_id = st.select_unload_item()
                assert item_id != -1 and st.site_buffer_free() > 0, (
                    "Cannot unload to site buffer"
                )
                st.crane_task_type = CRANE_UNLOAD
                duration = self.cfg.t_unload
            elif action == 3:
                item_id = st.select_best_buf_item()
                assert item_id != -1, "No legal item in site buffer"
                st.crane_task_type = CRANE_BUF
                self.buf_hoist_count += 1
                duration = float(st.hoist_time[item_id])
            else:
                raise ValueError(f"Unsupported AA action: {action}")

            st.crane_busy = True
            st.crane_target_item = item_id
            st.crane_free_t = st.t_now + duration
            self.push_event(st.crane_free_t, PRIO_RELEASE, EV_AA_CRANE_READY, item_id)

        else:
            raise ValueError(f"Unknown agent_id: {agent_id}")

        if self.cfg.enable_invariants:
            st.check_invariants()
        return inst_cost

    # =========================================================================
    # Event Settlement (Spec v4.0 Section 4.1)
    # =========================================================================
    def handle_event(self, ev: EventTuple) -> None:
        """Settle a single popped FEL event onto SoA state."""
        _, _, _, ev_type, entity_id = ev
        st = self.state

        if ev_type == EV_EXT_START:
            win = self._ext_windows_sorted[entity_id]
            if st.bed_state[win.bed_id] == BED_IDLE:
                st.bed_state[win.bed_id] = BED_EXT
                st.bed_free_t[win.bed_id] = win.t_end

        elif ev_type == EV_EXT_END:
            win = self._ext_windows_sorted[entity_id]
            if st.bed_state[win.bed_id] == BED_EXT:
                st.bed_state[win.bed_id] = BED_IDLE
                st.bed_mold[win.bed_id] = -1
                st.bed_free_t[win.bed_id] = 0.0

        elif ev_type == EV_SITE_CAP_CHANGE:
            evt = self._site_cap_sorted[entity_id]
            st.site_cap_max = evt.new_cap
            if int(np.sum(st.status == STATUS_SITE_BUF)) > st.site_cap_max:
                st.allow_shrink_overcap = True

        elif ev_type == EV_PA_BED_READY:
            bed_id = entity_id
            item_id = int(st.bed_item[bed_id])
            m_grp = int(st.mold_group[st.mold_type[item_id]])

            st.bed_state[bed_id] = BED_IDLE
            st.bed_item[bed_id] = -1
            st.bed_free_t[bed_id] = 0.0
            st.mold_locked[m_grp] -= 1

            if self.cfg.qc_fail_prob > 0.0 and self.np_random.random() < self.cfg.qc_fail_prob:
                st.status[item_id] = STATUS_POOL
                st.is_cured[item_id] = False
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

        elif ev_type == EV_PA_CURE_READY:
            if st.status[entity_id] == STATUS_FACTORY:
                st.is_cured[entity_id] = True

        elif ev_type == EV_AA_TRUCK_ARRIVE:
            truck_v = entity_id
            on_truck = np.flatnonzero(
                (st.status == STATUS_TRANSIT) & (st.truck_id == truck_v)
            )
            if self.cfg.qc_fail_prob > 0.0:
                kept = []
                for idx in on_truck:
                    if self.np_random.random() < self.cfg.qc_fail_prob:
                        st.status[idx] = STATUS_POOL
                        st.is_cured[idx] = False
                        st.truck_id[idx] = -1
                    else:
                        kept.append(int(idx))
                kept_arr = np.asarray(kept, dtype=np.int32)
            else:
                kept_arr = on_truck

            if len(kept_arr) > 0:
                st.status[kept_arr] = STATUS_TRUCK_SITE
                st.truck_state[truck_v] = TRUCK_SITE
                st.truck_arrive_t[truck_v] = st.t_now
                if not st.crane_activated:
                    st.crane_activated = True
            else:
                st.truck_state[truck_v] = TRUCK_FACTORY
                st.truck_arrive_t[truck_v] = 0.0

        elif ev_type == EV_AA_CRANE_READY:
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

            if st.allow_shrink_overcap:
                if int(np.sum(st.status == STATUS_SITE_BUF)) <= st.site_cap_max:
                    st.allow_shrink_overcap = False

            if old_truck != -1:
                rem = int(
                    np.sum((st.status == STATUS_TRUCK_SITE) & (st.truck_id == old_truck))
                )
                if rem == 0:
                    st.truck_state[old_truck] = TRUCK_TRANSIT
                    self.push_event(
                        st.t_now + self.cfg.t_transit,
                        PRIO_RELEASE,
                        EV_TA_TRUCK_RETURN,
                        old_truck,
                    )

        elif ev_type == EV_TA_TRUCK_RETURN:
            truck_v = entity_id
            st.truck_state[truck_v] = TRUCK_FACTORY
            st.truck_arrive_t[truck_v] = 0.0

        else:
            raise ValueError(f"Unknown FEL event_type: {ev_type}")

        if self.cfg.enable_invariants:
            st.check_invariants()

    # =========================================================================
    # Continuous Cost Integration & Terminal Penalties (Spec v4.0 Section 6)
    # =========================================================================
    def integrate_continuous_cost(self, t_prev: float, t_next: float) -> float:
        """Integrate holding, site occupancy, crane idle, and demurrage costs."""
        dt = t_next - t_prev
        if dt <= 0.0:
            return 0.0

        st = self.state
        n_inv = float(np.sum(st.status == STATUS_FACTORY))
        n_site = float(np.sum(st.status == STATUS_SITE_BUF))
        crane_idle_flag = 1.0 if (st.crane_activated and not st.crane_busy) else 0.0

        c_hold_dt = self.cfg.c_hold * n_inv * dt
        c_site_dt = self.cfg.c_site_occ * n_site * dt
        c_crane_dt = self.cfg.c_crane_idle * crane_idle_flag * dt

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

    def _effective_c_late_cap(self) -> float:
        if self.scenario.c_late_cap is not None:
            return self.scenario.c_late_cap
        return self.cfg.c_late_cap

    def _effective_total_prod_cost(self) -> float:
        if self.scenario.total_prod_cost_ref is not None:
            return self.scenario.total_prod_cost_ref
        return self.cfg.total_prod_cost_ref

    def _effective_max_time(self) -> float:
        return self.scenario.t_deadline * self.cfg.max_time_multiplier

    def calc_deadline_penalty(self) -> float:
        """Compute and record linear deadline penalty upon normal completion."""
        over_t = max(0.0, self.state.t_now - self.scenario.t_deadline)
        pen = min(self._effective_c_late_cap(), self.cfg.c_late * over_t)
        self.cost_breakdown["deadline"] += pen
        self.total_cost += pen
        return pen

    def calc_trunc_fail_penalty(self) -> float:
        """Compute anti-slacking penalty upon max_time failure (Spec v5.0 Section 5)."""
        over_t = max(0.0, self.state.t_now - self.scenario.t_deadline)
        c_deadline_now = min(self._effective_c_late_cap(), self.cfg.c_late * over_t)
        n_rem = int(np.sum(self.state.status != STATUS_DONE))
        c_unit_upper = (
            self.cfg.c_setup
            + self.cfg.c_trip
            + self.cfg.c_hold * 72.0
            + self.cfg.c_demurrage * 4.0
        )
        c_fail_margin = self._effective_total_prod_cost() * self.cfg.fail_margin_ratio
        raw_pen = c_deadline_now + n_rem * c_unit_upper + c_fail_margin
        self.trunc_fail_penalty += raw_pen
        self.total_cost += raw_pen
        return raw_pen

    # =========================================================================
    # Termination & Optional Trace Logging
    # =========================================================================
    def check_termination(self, valid_step_count: int) -> Dict[str, Any]:
        """Evaluate terminated / truncated flags strictly per Spec v5.0."""
        all_done = not self.state.has_unfinished_items()
        if all_done:
            return {
                "terminated": True,
                "truncated": False,
                "is_max_time_fail": False,
            }
        if self.state.t_now >= self._effective_max_time():
            return {
                "terminated": True,
                "truncated": False,
                "is_max_time_fail": True,
            }
        if valid_step_count >= self.cfg.max_steps(self.state.n_items):
            return {
                "terminated": False,
                "truncated": True,
                "is_max_time_fail": False,
            }
        return {
            "terminated": False,
            "truncated": False,
            "is_max_time_fail": False,
        }

    def record_trace(
        self,
        step_idx: int,
        dt: float,
        active_agent: Optional[str],
        action: Optional[int],
        mask: Optional[np.ndarray],
        is_auto_skip: bool,
        record_type: str = "action",
        event_type: Optional[str] = None,
        entity_id: Optional[int] = None,
        event_payload: Optional[Any] = None,
    ) -> None:
        """Append full event/state trace snapshot only when enable_trace is True."""
        if not self.cfg.enable_trace:
            return
        st = self.state
        self.trace_log.append(
            {
                "step_idx": int(step_idx),
                "record_type": record_type,
                "t_now": float(st.t_now),
                "dt": float(dt),
                "active_agent": active_agent,
                "entity_id": int(entity_id) if entity_id is not None else None,
                "action": int(action) if action is not None else None,
                "event_type": event_type,
                "event_payload": event_payload,
                "mask": mask.tolist() if mask is not None else None,
                "is_auto_skip": bool(is_auto_skip),
                "bed_state": st.bed_state.tolist(),
                "bed_mold": st.bed_mold.tolist(),
                "bed_item": st.bed_item.tolist(),
                "mold_locked": st.mold_locked.tolist(),
                "truck_state": st.truck_state.tolist(),
                "truck_arrive_t": [float(x) for x in st.truck_arrive_t.tolist()],
                "crane_busy": bool(st.crane_busy),
                "crane_target_item": int(st.crane_target_item),
                "crane_task_type": int(st.crane_task_type),
                "item_status": st.status.tolist(),
                "item_is_cured": st.is_cured.tolist(),
                "status_counts": [int(np.sum(st.status == s)) for s in range(7)],
                "is_cured": int(st.count_factory_ready()),
                "is_cured_total": int(np.sum(st.is_cured)),
                "truck_counts": [int(np.sum(st.truck_state == c)) for c in range(3)],
                "site_cap": int(st.site_cap_max),
                "cost_breakdown": {k: float(v) for k, v in self.cost_breakdown.items()},
                "trunc_fail_penalty": float(self.trunc_fail_penalty),
                "total_cost": float(self.total_cost),
            }
        )
