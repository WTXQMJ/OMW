"""Structure-of-Arrays (SoA) physical state representation and invariant checks."""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig
from utils.dag_utils import (
    build_dag_arrays,
    compute_cpm_latest_start,
    compute_critical_path_weights,
)


# Lifecycle status codes (Spec v4.0 Section 2.1)
STATUS_POOL: int = 0
STATUS_PROD: int = 1
STATUS_FACTORY: int = 2
STATUS_TRANSIT: int = 3
STATUS_TRUCK_SITE: int = 4
STATUS_SITE_BUF: int = 5
STATUS_DONE: int = 6

# Bed state codes
BED_IDLE: int = 0
BED_BUSY: int = 1
BED_EXT: int = 2

# Truck state codes
TRUCK_FACTORY: int = 0
TRUCK_TRANSIT: int = 1
TRUCK_SITE: int = 2

# Crane task codes
CRANE_NONE: int = 0
CRANE_JIT: int = 1
CRANE_UNLOAD: int = 2
CRANE_BUF: int = 3


class StateArrays:
    """Vectorized SoA memory layout for precast supply chain simulation."""

    def __init__(self, scenario: ScenarioConfig, cfg: EnvConfig) -> None:
        self.scenario = scenario
        self.cfg = cfg
        self.n_items: int = len(scenario.items)
        self.m_beds: int = scenario.m_beds
        self.v_total: int = scenario.v_total
        self.n_mold_types: int = len(scenario.mold_group_map)
        self.n_mold_groups: int = len(scenario.mold_group_totals)

        # Static item arrays
        self.spec_names: List[str] = [it.spec_name for it in scenario.items]
        self.is_special = np.array([it.is_special for it in scenario.items], dtype=bool)
        self.mold_type = np.array([it.mold_type for it in scenario.items], dtype=np.int32)
        self.proc_time = np.array([it.proc_time for it in scenario.items], dtype=np.float32)
        self.cure_time = np.array([it.cure_time for it in scenario.items], dtype=np.float32)
        self.hoist_time = np.array([it.hoist_time for it in scenario.items], dtype=np.float32)
        self.volume = np.array([it.volume for it in scenario.items], dtype=np.float32)
        self.weight = np.array([it.weight for it in scenario.items], dtype=np.float32)
        self.due_date = np.array([it.due_date for it in scenario.items], dtype=np.float32)

        # Static DAG arrays & CPM latest start
        self.dag_children, self.initial_in_degree, self.descendants = build_dag_arrays(
            self.n_items, scenario.edges
        )
        self.cp_weights = compute_critical_path_weights(self.n_items, self.descendants)
        item_min_durations = self.proc_time + self.cure_time + self.hoist_time
        self.latest_start = compute_cpm_latest_start(
            self.n_items,
            self.dag_children,
            item_min_durations,
            self.due_date,
            scenario.edges,
        )

        # Static mold group mappings
        self.mold_group = np.array(scenario.mold_group_map, dtype=np.int32)
        self.mold_total = np.array(scenario.mold_group_totals, dtype=np.int32)

        # Dynamic arrays (initialized in reset)
        self.status = np.zeros(self.n_items, dtype=np.int8)
        self.is_cured = np.zeros(self.n_items, dtype=bool)
        self.in_degree = self.initial_in_degree.copy()
        self.truck_id = np.full(self.n_items, -1, dtype=np.int32)

        self.bed_state = np.zeros(self.m_beds, dtype=np.int8)
        self.bed_mold = np.full(self.m_beds, -1, dtype=np.int32)
        self.bed_item = np.full(self.m_beds, -1, dtype=np.int32)
        self.bed_free_t = np.zeros(self.m_beds, dtype=np.float64)

        self.mold_locked = np.zeros(self.n_mold_groups, dtype=np.int32)

        self.truck_state = np.zeros(self.v_total, dtype=np.int8)
        self.truck_arrive_t = np.zeros(self.v_total, dtype=np.float64)

        self.crane_busy: bool = False
        self.crane_free_t: float = 0.0
        self.crane_activated: bool = False
        self.crane_target_item: int = -1
        self.crane_task_type: int = CRANE_NONE

        self.site_cap_max: int = scenario.initial_site_cap
        self.allow_shrink_overcap: bool = False
        self.t_now: float = 0.0
        self._last_invariant_t: float = 0.0

    @classmethod
    def from_scenario(cls, scenario: ScenarioConfig, cfg: EnvConfig) -> "StateArrays":
        """Create a fresh StateArrays instance from a validated ScenarioConfig."""
        return cls(scenario=scenario, cfg=cfg)

    def reset(self) -> None:
        """Reset all dynamic state arrays to initial episode conditions."""
        self.status.fill(STATUS_POOL)
        self.is_cured.fill(False)
        np.copyto(self.in_degree, self.initial_in_degree)
        self.truck_id.fill(-1)

        self.bed_state.fill(BED_IDLE)
        self.bed_mold.fill(-1)
        self.bed_item.fill(-1)
        self.bed_free_t.fill(0.0)

        self.mold_locked.fill(0)

        self.truck_state.fill(TRUCK_FACTORY)
        self.truck_arrive_t.fill(0.0)

        self.crane_busy = False
        self.crane_free_t = 0.0
        self.crane_activated = False
        self.crane_target_item = -1
        self.crane_task_type = CRANE_NONE

        self.site_cap_max = self.scenario.initial_site_cap
        self.allow_shrink_overcap = False
        self.t_now = 0.0
        self._last_invariant_t = 0.0

    # =========================================================================
    # Rolling Buffer & Priority Scoring (Spec v1.0 Section 5.2)
    # =========================================================================
    def compute_admission_scores(self, indices: np.ndarray) -> np.ndarray:
        """Compute dynamic priority admission scores P_i(t) for pool items."""
        if len(indices) == 0:
            return np.zeros(0, dtype=np.float64)
        slack = (
            self.due_date[indices]
            - self.t_now
            - self.proc_time[indices]
            - self.cure_time[indices]
            - self.cfg.t_transit
        )
        in_deg_bonus = self.cfg.admission_beta * (self.in_degree[indices] == 0)
        cp_bonus = self.cfg.admission_gamma * self.cp_weights[indices]
        return (-slack + in_deg_bonus + cp_bonus).astype(np.float64)

    def get_rolling_window(self, k_window: Optional[int] = None) -> np.ndarray:
        """Return fixed-length K array of top-priority pool item IDs (-1 padded)."""
        k = self.cfg.k_window if k_window is None else k_window
        window = np.full(k, -1, dtype=np.int32)
        pool_idx = np.flatnonzero(self.status == STATUS_POOL)
        if len(pool_idx) == 0:
            return window

        scores = self.compute_admission_scores(pool_idx)
        # Deterministic sort: descending score, tie-break by ascending item_id
        order = np.lexsort((pool_idx, -scores))
        top_items = pool_idx[order[:k]]
        window[: len(top_items)] = top_items
        return window

    # =========================================================================
    # Assembly Urgency & Target Selection (Spec v2.0 Section 5.1)
    # =========================================================================
    def compute_urgency(self, indices: np.ndarray) -> np.ndarray:
        """Compute structural assembly urgency U_i(t) for given item indices."""
        if len(indices) == 0:
            return np.zeros(0, dtype=np.float64)
        topo_term = self.descendants[indices].astype(np.float64) / float(max(self.n_items, 1))
        t_proj = float(max(self.scenario.t_deadline, 1.0))
        time_term = 1.0 - (self.latest_start[indices].astype(np.float64) - self.t_now) / t_proj
        return self.cfg.urgency_w1 * topo_term + self.cfg.urgency_w2 * time_term

    def _select_best_by_urgency(self, indices: np.ndarray) -> int:
        if len(indices) == 0:
            return -1
        urgencies = self.compute_urgency(indices)
        order = np.lexsort((indices, -urgencies))
        return int(indices[order[0]])

    def select_best_jit_item(self) -> int:
        """Select highest-urgency ready item (InDegree == 0) on site trucks."""
        cand = np.flatnonzero((self.status == STATUS_TRUCK_SITE) & (self.in_degree == 0))
        return self._select_best_by_urgency(cand)

    def select_best_buf_item(self) -> int:
        """Select highest-urgency ready item (InDegree == 0) in site buffer."""
        cand = np.flatnonzero((self.status == STATUS_SITE_BUF) & (self.in_degree == 0))
        return self._select_best_by_urgency(cand)

    def get_head_site_truck(self) -> int:
        """Return the earliest-arrived parked truck ID at site, or -1 if none."""
        parked = np.flatnonzero(self.truck_state == TRUCK_SITE)
        if len(parked) == 0:
            return -1
        order = np.lexsort((parked, self.truck_arrive_t[parked]))
        return int(parked[order[0]])

    def select_unload_item(self) -> int:
        """Select 1 item from the head parked truck to unload into site buffer.

        Prefers non-urgent items (InDegree > 0) with lowest urgency; if all items
        on the head truck have InDegree == 0, picks the lowest-urgency item.
        """
        head_truck = self.get_head_site_truck()
        if head_truck == -1:
            return -1
        on_truck = np.flatnonzero(
            (self.status == STATUS_TRUCK_SITE) & (self.truck_id == head_truck)
        )
        if len(on_truck) == 0:
            return -1

        non_ready = on_truck[self.in_degree[on_truck] > 0]
        pool = non_ready if len(non_ready) > 0 else on_truck
        urgencies = self.compute_urgency(pool)
        order = np.lexsort((pool, urgencies))
        return int(pool[order[0]])

    # =========================================================================
    # Transport Demand-Pull Pre-Sorter & Pre-Packing (Spec v2.0 Section 4.2)
    # =========================================================================
    def classify_factory_ready(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (urgent_sorted, normal_sorted) arrays of cured factory inventory."""
        ready_idx = np.flatnonzero((self.status == STATUS_FACTORY) & self.is_cured)
        if len(ready_idx) == 0:
            empty = np.zeros(0, dtype=np.int32)
            return empty, empty

        urgent_mask = self.in_degree[ready_idx] <= 1
        urgent_idx = ready_idx[urgent_mask]
        normal_idx = ready_idx[~urgent_mask]

        if len(urgent_idx) > 0:
            urgencies = self.compute_urgency(urgent_idx)
            urgent_idx = urgent_idx[np.lexsort((urgent_idx, -urgencies))]

        if len(normal_idx) > 0:
            rem_slack = (
                self.due_date[normal_idx]
                - self.t_now
                - self.hoist_time[normal_idx]
                - self.cfg.t_transit
            )
            normal_idx = normal_idx[np.lexsort((normal_idx, rem_slack))]

        return urgent_idx, normal_idx

    def _can_pack_discrete_normal(self, n_94: int, n_28: int) -> bool:
        """Check 4 discrete truck packing rules for normal precast panels."""
        return (
            (n_94 == 0 and n_28 <= 6)
            or (n_94 == 1 and n_28 <= 2)
            or (n_94 == 2 and n_28 == 0)
        )

    def _pack_discrete_rules(self, ordered_candidates: np.ndarray) -> Tuple[List[int], float]:
        if len(ordered_candidates) == 0:
            return [], 0.0

        first = int(ordered_candidates[0])
        if self.is_special[first]:
            return [first], 1.0

        selected: List[int] = []
        n_94 = 0
        n_28 = 0
        for raw_idx in ordered_candidates:
            idx = int(raw_idx)
            if self.is_special[idx]:
                continue  # Special and normal panels cannot be mixed
            name = self.spec_names[idx]
            cand_94 = n_94 + (1 if name.startswith("9.4") else 0)
            cand_28 = n_28 + (1 if name.startswith("2.8") else 0)
            if cand_94 == n_94 and cand_28 == n_28:
                # Fallback for custom non-26-item normal specs under discrete mode
                if len(selected) == 0:
                    return [idx], 1.0
                continue
            if self._can_pack_discrete_normal(cand_94, cand_28):
                selected.append(idx)
                n_94 = cand_94
                n_28 = cand_28
                if (n_94 == 2 and n_28 == 0) or (n_94 == 0 and n_28 == 6) or (n_94 == 1 and n_28 == 2):
                    break

        load_ratio = min(1.0, n_94 / 2.0 + n_28 / 6.0) if selected else 0.0
        return selected, float(load_ratio)

    def _pack_knapsack(self, ordered_candidates: np.ndarray) -> Tuple[List[int], float]:
        if len(ordered_candidates) == 0:
            return [], 0.0
        w_max = self.scenario.truck_max_weight
        v_max = self.scenario.truck_max_volume
        cur_w = 0.0
        cur_v = 0.0
        selected: List[int] = []
        for raw_idx in ordered_candidates:
            idx = int(raw_idx)
            iw = float(self.weight[idx])
            iv = float(self.volume[idx])
            if cur_w + iw <= w_max + 1e-6 and cur_v + iv <= v_max + 1e-6:
                selected.append(idx)
                cur_w += iw
                cur_v += iv
        load_ratio = min(1.0, max(cur_w / w_max, cur_v / v_max)) if selected else 0.0
        return selected, float(load_ratio)

    def preview_load(self, mode: str) -> Tuple[List[int], float]:
        """Preview truck loading batch and load ratio for TA Action 1 or 2."""
        urgent_idx, normal_idx = self.classify_factory_ready()
        if mode == "urgent":
            candidates = urgent_idx
        elif mode == "consol":
            candidates = np.concatenate([urgent_idx, normal_idx])
        else:
            raise ValueError(f"Unknown preview_load mode: {mode}")

        if self.scenario.packing_mode == "discrete_rules":
            return self._pack_discrete_rules(candidates)
        return self._pack_knapsack(candidates)

    def fits_in_one_truck(self, item_indices: Sequence[int]) -> bool:
        """Return True if all given items can fit into a single truckload."""
        if len(item_indices) == 0:
            return True
        arr = np.asarray(item_indices, dtype=np.int32)
        if self.scenario.packing_mode == "discrete_rules":
            if np.any(self.is_special[arr]):
                return len(arr) == 1
            n_94 = sum(1 for i in arr if self.spec_names[int(i)].startswith("9.4"))
            n_28 = sum(1 for i in arr if self.spec_names[int(i)].startswith("2.8"))
            if n_94 + n_28 == len(arr):
                return self._can_pack_discrete_normal(n_94, n_28)
            return len(arr) == 1
        return (
            float(np.sum(self.weight[arr])) <= self.scenario.truck_max_weight + 1e-6
            and float(np.sum(self.volume[arr])) <= self.scenario.truck_max_volume + 1e-6
        )

    # =========================================================================
    # Convenience Queries
    # =========================================================================
    def site_buffer_free(self) -> int:
        """Remaining free slots in site buffer (clamped at 0 during shrink)."""
        occ = int(np.sum(self.status == STATUS_SITE_BUF))
        return max(0, self.site_cap_max - occ)

    def has_unfinished_items(self) -> bool:
        """Return True if any item has not yet reached STATUS_DONE."""
        return bool(np.any(self.status != STATUS_DONE))

    def count_factory_inventory(self) -> int:
        """Total items currently in factory storage (curing + cured)."""
        return int(np.sum(self.status == STATUS_FACTORY))

    def count_factory_ready(self) -> int:
        """Items in factory storage that have finished curing and can ship."""
        return int(np.sum((self.status == STATUS_FACTORY) & self.is_cured))

    # =========================================================================
    # Five Physical Conservation Invariants (Spec v4.0 Section 5.1)
    # =========================================================================
    def check_invariants(self) -> None:
        """Assert all 5 hard physical conservation laws across SoA arrays."""
        # 1. Item lifecycle & truck binding conservation
        assert np.all((self.status >= STATUS_POOL) & (self.status <= STATUS_DONE)), (
            "Invalid status value outside [0, 6]"
        )
        total_by_status = sum(int(np.sum(self.status == s)) for s in range(7))
        assert total_by_status == self.n_items, (
            f"Item conservation violated: {total_by_status} != {self.n_items}"
        )

        non_truck_mask = np.isin(
            self.status,
            [STATUS_POOL, STATUS_PROD, STATUS_FACTORY, STATUS_SITE_BUF, STATUS_DONE],
        )
        assert np.all(self.truck_id[non_truck_mask] == -1), (
            "Non-truck item must have truck_id == -1"
        )

        transit_items = np.flatnonzero(self.status == STATUS_TRANSIT)
        if len(transit_items) > 0:
            tids = self.truck_id[transit_items]
            assert np.all((tids >= 0) & (tids < self.v_total)), "Invalid transit truck_id"
            assert np.all(self.truck_state[tids] == TRUCK_TRANSIT), (
                "Transit item must bind to TRUCK_TRANSIT"
            )

        site_truck_items = np.flatnonzero(self.status == STATUS_TRUCK_SITE)
        if len(site_truck_items) > 0:
            tids = self.truck_id[site_truck_items]
            assert np.all((tids >= 0) & (tids < self.v_total)), "Invalid site truck_id"
            assert np.all(self.truck_state[tids] == TRUCK_SITE), (
                "Site-truck item must bind to TRUCK_SITE"
            )

        # 2. Fleet conservation
        assert np.all((self.truck_state >= TRUCK_FACTORY) & (self.truck_state <= TRUCK_SITE)), (
            "Invalid truck_state outside [0, 2]"
        )
        total_trucks = sum(int(np.sum(self.truck_state == c)) for c in range(3))
        assert total_trucks == self.v_total, (
            f"Fleet conservation violated: {total_trucks} != {self.v_total}"
        )

        # 3. Bed & Mold DRC dual conservation
        assert np.all((self.bed_state >= BED_IDLE) & (self.bed_state <= BED_EXT)), (
            "Invalid bed_state outside [0, 2]"
        )
        total_beds = sum(int(np.sum(self.bed_state == b)) for b in range(3))
        assert total_beds == self.m_beds, (
            f"Bed conservation violated: {total_beds} != {self.m_beds}"
        )
        assert np.all((self.mold_locked >= 0) & (self.mold_locked <= self.mold_total)), (
            "Mold lock bounds violated"
        )
        busy_beds = int(np.sum(self.bed_state == BED_BUSY))
        assert int(np.sum(self.mold_locked)) == busy_beds, (
            f"Mold lock sum {int(np.sum(self.mold_locked))} != busy beds {busy_beds}"
        )
        assert int(np.sum(self.status == STATUS_PROD)) == busy_beds, (
            "Items in STATUS_PROD must equal busy beds"
        )

        # 4. Site buffer capacity & monotonic clock conservation
        site_occ = int(np.sum(self.status == STATUS_SITE_BUF))
        if not self.allow_shrink_overcap:
            assert site_occ <= self.site_cap_max, (
                f"Site buffer overflow: {site_occ} > {self.site_cap_max}"
            )
        assert self.t_now >= self._last_invariant_t - 1e-12, (
            f"Clock moved backward: {self.t_now} < {self._last_invariant_t}"
        )
        self._last_invariant_t = self.t_now

        # 5. DAG irreversibility conservation
        assert np.all(self.in_degree >= 0), "Negative DAG in_degree detected"
        done_items = np.flatnonzero(self.status == STATUS_DONE)
        if len(done_items) > 0:
            assert np.all(self.in_degree[done_items] == 0), (
                "Completed item cannot have non-zero in_degree"
            )
