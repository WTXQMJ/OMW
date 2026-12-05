"""Asynchronous multi-agent RL environment wrapper for OMW."""

from typing import Any, Dict, Optional, Set, Tuple
import numpy as np

from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig, build_default_26_item_scenario
from env.action_masker import ActionMasker
from env.des_engine import (
    DESEngine,
    DeadlockError,
    EV_AA_CRANE_READY,
    EV_AA_TRUCK_ARRIVE,
    EV_EXT_END,
    EV_EXT_START,
    EV_PA_BED_READY,
    EV_PA_CURE_READY,
    EV_SITE_CAP_CHANGE,
    EV_TA_TRUCK_RETURN,
)
from env.obs_builder import ObsBuilder
from env.state_arrays import BED_IDLE, TRUCK_FACTORY, TRUCK_SITE


TransitionTuple = Tuple[float, np.ndarray, Optional[np.ndarray], bool, bool]


class OMWEnv:
    """Event-driven asynchronous MARL environment with Auto-skip and PBRS."""

    def __init__(
        self,
        scenario: Optional[ScenarioConfig] = None,
        cfg: Optional[EnvConfig] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else EnvConfig()
        self.scenario = (
            scenario if scenario is not None else build_default_26_item_scenario()
        )
        self.engine = DESEngine(self.scenario, self.cfg)
        self.masker = ActionMasker(self.cfg)
        self.obs_builder = ObsBuilder(self.cfg, self.masker)

        self.rng: np.random.Generator = np.random.default_rng(0)
        self.alpha: float = self.cfg.alpha_init
        self.soft_mask_on: bool = self.cfg.enable_mask_annealing

        self.valid_step_count: int = 0
        self.auto_skip_count: int = 0
        self.acc_cost: Dict[str, float] = {"PA": 0.0, "TA": 0.0, "AA": 0.0}
        self.last_phi: Dict[str, Optional[float]] = {"PA": None, "TA": None, "AA": None}
        self.wait_locked: Dict[str, Any] = {"PA": set(), "TA": False, "AA": False}

        self.current_agent: Optional[str] = None
        self.current_eid: int = 0
        self.current_obs: Optional[np.ndarray] = None
        self.current_mask: Optional[np.ndarray] = None
        self._last_window: Optional[np.ndarray] = None

    def _compute_alpha(self, progress: float) -> float:
        p_s = self.cfg.alpha_anneal_start
        p_e = self.cfg.alpha_anneal_end
        if p_e <= p_s:
            return 0.0 if progress >= p_e else self.cfg.alpha_init
        ratio = float(np.clip(1.0 - (progress - p_s) / (p_e - p_s), 0.0, 1.0))
        return self.cfg.alpha_init * ratio

    def _compute_phi(self) -> float:
        """Compute global progress potential Phi(s) in [-1.0, 0.0] (Spec v5.0 Section 3.1)."""
        weights = np.asarray(self.cfg.potential_weights, dtype=np.float64)
        st = self.engine.state
        return float(np.mean(weights[st.status] - 1.0))

    def _add_cost_to_all(self, amount: float) -> None:
        if amount == 0.0:
            return
        for ag in ("PA", "TA", "AA"):
            self.acc_cost[ag] += amount

    def _lock_wait(self, agent_id: str, entity_id: int) -> None:
        if agent_id == "PA":
            locked_set: Set[int] = self.wait_locked["PA"]
            locked_set.add(entity_id)
        else:
            self.wait_locked[agent_id] = True

    def _unlock_wait_by_event(self, ev_type: str) -> None:
        if ev_type in (EV_PA_BED_READY, EV_EXT_START, EV_EXT_END):
            self.wait_locked["PA"].clear()
        if ev_type in (
            EV_PA_CURE_READY,
            EV_TA_TRUCK_RETURN,
            EV_SITE_CAP_CHANGE,
            EV_AA_CRANE_READY,
        ):
            self.wait_locked["TA"] = False
        if ev_type == EV_PA_BED_READY and self.cfg.cure_on_bed:
            self.wait_locked["TA"] = False
        if ev_type in (EV_AA_TRUCK_ARRIVE, EV_SITE_CAP_CHANGE):
            self.wait_locked["AA"] = False
        if ev_type == EV_AA_CRANE_READY:
            curr_win = self.engine.state.get_rolling_window()
            if self._last_window is None or not np.array_equal(curr_win, self._last_window):
                self.wait_locked["PA"].clear()
                self._last_window = curr_win

    def _find_ready_entity_in_order(self) -> Optional[Tuple[str, int]]:
        """Scan PA -> TA -> AA for the first ready, non-wait-locked entity."""
        st = self.engine.state

        # 1. PA: any idle bed not locked by Wait
        for bed_id in range(st.m_beds):
            if st.bed_state[bed_id] == BED_IDLE and bed_id not in self.wait_locked["PA"]:
                return "PA", bed_id

        # 2. TA: cured factory inventory > 0 and factory truck available
        if not self.wait_locked["TA"]:
            if st.count_factory_ready() > 0 and np.any(st.truck_state == TRUCK_FACTORY):
                return "TA", 0

        # 3. AA: crane idle and (site trucks > 0 or site buffer > 0)
        if not self.wait_locked["AA"] and not st.crane_busy:
            has_site_truck = bool(np.any(st.truck_state == TRUCK_SITE))
            has_site_buf = bool(np.any(st.status == 5))
            if has_site_truck or has_site_buf:
                return "AA", 0

        return None

    def _build_info(self, term_state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "t_now": self.engine.state.t_now,
            "valid_steps": self.valid_step_count,
            "auto_skip_steps": self.auto_skip_count,
            "cost_breakdown": dict(self.engine.cost_breakdown),
            "trunc_fail_penalty": self.engine.trunc_fail_penalty,
            "total_cost": self.engine.total_cost,
            "terminated": term_state["terminated"],
            "truncated": term_state["truncated"],
            "is_max_time_fail": term_state["is_max_time_fail"],
            "next_obs": self.current_obs,
            "next_mask": self.current_mask,
            "global_state": self.obs_builder.build_global_state(
                self.engine, self.current_agent, self.current_eid
            ),
        }

    def _advance_until_decision(
        self,
    ) -> Tuple[Optional[str], int, Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        retried_empty_fel = False
        while True:
            term_state = self.engine.check_termination(self.valid_step_count)
            if term_state["terminated"] or term_state["truncated"]:
                if term_state["is_max_time_fail"]:
                    self._add_cost_to_all(self.engine.calc_trunc_fail_penalty())
                elif term_state["terminated"]:
                    self._add_cost_to_all(self.engine.calc_deadline_penalty())
                self.engine.record_trace(
                    step_idx=self.valid_step_count + self.auto_skip_count,
                    dt=0.0,
                    active_agent=None,
                    action=None,
                    mask=None,
                    is_auto_skip=False,
                    record_type="terminal",
                )
                self.current_agent = None
                self.current_eid = 0
                self.current_obs = None
                self.current_mask = None
                return None, 0, None, None, term_state

            candidate = self._find_ready_entity_in_order()
            if candidate is not None:
                ag, eid = candidate
                fel_empty = len(self.engine.fel) == 0
                mask = self.masker.get_mask(
                    ag, eid, self.engine, fel_empty=fel_empty, soft_mask=self.soft_mask_on
                )
                n_legal = int(np.sum(mask))
                if n_legal == 1:
                    only_act = int(np.argmax(mask))
                    self.auto_skip_count += 1
                    self.engine.record_trace(
                        step_idx=self.valid_step_count + self.auto_skip_count,
                        dt=0.0,
                        active_agent=ag,
                        action=only_act,
                        mask=mask,
                        is_auto_skip=True,
                        record_type="action",
                        entity_id=eid,
                    )
                    if only_act == 0:
                        self._lock_wait(ag, eid)
                    else:
                        inst_cost = self.engine.apply_action(ag, eid, only_act)
                        self._add_cost_to_all(inst_cost)
                        retried_empty_fel = False
                    continue

                if n_legal >= 2:
                    self.valid_step_count += 1
                    obs = self.obs_builder.build(ag, eid, self.engine)
                    self.current_agent = ag
                    self.current_eid = eid
                    self.current_obs = obs
                    self.current_mask = mask
                    return ag, eid, obs, mask, term_state

            # No non-locked ready agent can act at t_now
            if len(self.engine.fel) == 0:
                # Clear Wait locks once if FEL is empty so all ready agents (PA -> TA -> AA) are re-evaluated
                if not retried_empty_fel and (
                    self.wait_locked["PA"] or self.wait_locked["TA"] or self.wait_locked["AA"]
                ):
                    self.wait_locked["PA"].clear()
                    self.wait_locked["TA"] = False
                    self.wait_locked["AA"] = False
                    retried_empty_fel = True
                    continue
                st = self.engine.state
                status_counts = np.bincount(st.status, minlength=7).tolist()
                truck_counts = np.bincount(st.truck_state, minlength=4).tolist()
                raise DeadlockError(
                    f"FEL is empty while project remains unfinished! "
                    f"t_now={st.t_now:.2f}, status_counts={status_counts}, "
                    f"truck_counts={truck_counts}, bed_state={st.bed_state.tolist()}, "
                    f"crane_busy={st.crane_busy}, wait_locked={self.wait_locked}"
                )

            t_next = float(self.engine.fel[0][0])
            t_prev = self.engine.state.t_now
            dt = t_next - t_prev
            if dt > 0.0:
                cont_cost = self.engine.integrate_continuous_cost(t_prev, t_next)
                self._add_cost_to_all(cont_cost)
                self.engine.state.t_now = t_next
                self.engine.record_trace(
                    step_idx=self.valid_step_count + self.auto_skip_count,
                    dt=dt,
                    active_agent=None,
                    action=None,
                    mask=None,
                    is_auto_skip=False,
                    record_type="time_advance",
                )

            events = self.engine.pop_all_at(t_next)
            for ev in events:
                self.engine.handle_event(ev)
                self._unlock_wait_by_event(ev[3])
                self.engine.record_trace(
                    step_idx=self.valid_step_count + self.auto_skip_count,
                    dt=0.0,
                    active_agent=None,
                    action=None,
                    mask=None,
                    is_auto_skip=False,
                    record_type="event",
                    event_type=ev[3],
                    entity_id=ev[2],
                    event_payload=ev[4],
                )

    def reset(
        self, seed: Optional[int] = None, progress: float = 0.0
    ) -> Tuple[Optional[str], Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        """Reset environment and advance to the first multi-choice decision point."""
        self.rng = np.random.default_rng(seed)
        self.alpha = self._compute_alpha(progress)
        self.soft_mask_on = (
            self.cfg.enable_mask_annealing and progress < self.cfg.soft_mask_anneal_end
        )
        self.engine.reset(self.rng)

        self.valid_step_count = 0
        self.auto_skip_count = 0
        self.acc_cost = {"PA": 0.0, "TA": 0.0, "AA": 0.0}
        self.last_phi = {"PA": None, "TA": None, "AA": None}
        self.wait_locked = {"PA": set(), "TA": False, "AA": False}
        self._last_window = self.engine.state.get_rolling_window()

        ag, eid, obs, mask, term_state = self._advance_until_decision()
        if ag is not None:
            self.last_phi[ag] = self._compute_phi()
        return ag, obs, mask, self._build_info(term_state)

    def step(
        self, active_agent: str, action: int
    ) -> Tuple[Optional[str], Dict[str, TransitionTuple], Dict[str, Any]]:
        """Execute one agent decision and advance to next decision or termination."""
        assert active_agent == self.current_agent, (
            f"Expected agent {self.current_agent}, got {active_agent}"
        )
        assert self.current_mask is not None and self.current_mask[action] == 1, (
            f"Illegal action {action} for {active_agent} under mask {self.current_mask}"
        )

        self.engine.record_trace(
            step_idx=self.valid_step_count + self.auto_skip_count,
            dt=0.0,
            active_agent=active_agent,
            action=action,
            mask=self.current_mask,
            is_auto_skip=False,
            record_type="action",
            entity_id=self.current_eid,
        )

        if action == 0:
            self._lock_wait(active_agent, self.current_eid)
        else:
            inst_cost = self.engine.apply_action(active_agent, self.current_eid, action)
            self._add_cost_to_all(inst_cost)

        next_agent, _, next_obs, next_mask, term_state = self._advance_until_decision()
        transitions: Dict[str, TransitionTuple] = {}
        phi_now = self._compute_phi()
        c_ref = self.cfg.reference_core_cost

        if term_state["terminated"] or term_state["truncated"]:
            s_final_obs = self.obs_builder.build_all(self.engine)
            for ag in ("PA", "TA", "AA"):
                if self.last_phi[ag] is not None:
                    r_cost = -self.acc_cost[ag] / c_ref
                    if term_state["is_max_time_fail"]:
                        r_shaping = 0.0
                    else:
                        r_shaping = self.alpha * (self.cfg.gamma * phi_now - self.last_phi[ag])
                    transitions[ag] = (
                        float(r_cost + r_shaping),
                        s_final_obs[ag],
                        None,
                        term_state["terminated"],
                        term_state["truncated"],
                    )
                self.acc_cost[ag] = 0.0
            return None, transitions, self._build_info(term_state)

        if next_agent is not None:
            if self.last_phi[next_agent] is not None:
                r_cost = -self.acc_cost[next_agent] / c_ref
                r_shaping = self.alpha * (
                    self.cfg.gamma * phi_now - self.last_phi[next_agent]
                )
                transitions[next_agent] = (
                    float(r_cost + r_shaping),
                    next_obs,
                    next_mask,
                    False,
                    False,
                )
                self.acc_cost[next_agent] = 0.0
            self.last_phi[next_agent] = phi_now

        return next_agent, transitions, self._build_info(term_state)

    def get_global_state(self, append_agent_id: bool = False) -> np.ndarray:
        """Return 25-dim (or 28-dim) global Critic state for the current decision."""
        return self.obs_builder.build_global_state(
            self.engine,
            active_agent=self.current_agent,
            entity_id=self.current_eid,
            append_agent_id=append_agent_id,
        )
