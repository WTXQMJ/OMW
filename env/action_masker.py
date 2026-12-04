"""Dynamic action masking and anti-deadlock rules for PA, TA, and AA."""

import numpy as np

from config.env_config import EnvConfig
from env.des_engine import DESEngine
from env.state_arrays import (
    STATUS_FACTORY,
    STATUS_POOL,
    STATUS_PROD,
    TRUCK_FACTORY,
    TRUCK_SITE,
)


class ActionMasker:
    """Computes legal action masks and applies annealing / anti-deadlock patches."""

    def __init__(self, cfg: EnvConfig) -> None:
        self.cfg = cfg

    def get_mask(
        self,
        agent_id: str,
        entity_id: int,
        engine: DESEngine,
        fel_empty: bool,
        soft_mask: bool,
    ) -> np.ndarray:
        """Dispatch mask generation for the given active agent and entity."""
        if agent_id == "PA":
            return self.get_pa_mask(entity_id, engine, fel_empty, soft_mask)
        if agent_id == "TA":
            return self.get_ta_mask(engine, fel_empty)
        if agent_id == "AA":
            return self.get_aa_mask(engine, fel_empty, soft_mask)
        raise ValueError(f"Unknown agent_id: {agent_id}")

    def get_next_ext_window_dt(self, bed_id: int, engine: DESEngine) -> float:
        """Return hours until the next external unavailable window on bed_id."""
        t_now = engine.state.t_now
        for win in engine._ext_windows_sorted:
            if win.bed_id == bed_id and win.t_start > t_now + 1e-12:
                return win.t_start - t_now
        return float("inf")

    def get_pa_mask(
        self, bed_id: int, engine: DESEngine, fel_empty: bool, soft_mask: bool
    ) -> np.ndarray:
        """Generate Discrete(K + 1) mask for Production Agent on ready bed_id."""
        st = engine.state
        k_win = self.cfg.k_window
        mask = np.zeros(k_win + 1, dtype=np.int8)

        dt_to_ext = self.get_next_ext_window_dt(bed_id, engine)
        cur_mold = int(st.bed_mold[bed_id])
        has_same_mold_valid = False

        window = st.get_rolling_window(k_win)
        for k, raw_id in enumerate(window):
            item_id = int(raw_id)
            if item_id == -1:
                continue
            m_type = int(st.mold_type[item_id])
            m_grp = int(st.mold_group[m_type])
            if int(st.mold_total[m_grp]) - int(st.mold_locked[m_grp]) <= 0:
                continue  # DRC mold group exclusive lock
            setup_dt = 0.0 if cur_mold == m_type else self.cfg.setup_time
            cure_dt = float(st.cure_time[item_id]) if self.cfg.cure_on_bed else 0.0
            total_dt = setup_dt + float(st.proc_time[item_id]) + cure_dt
            if total_dt > dt_to_ext + 1e-9:
                continue  # Prevent external window clamping
            mask[k + 1] = 1
            if cur_mold == m_type:
                has_same_mold_valid = True

        mask[0] = 1
        if fel_empty and np.any(mask[1:] == 1):
            mask[0] = 0  # Global empty-FEL anti-deadlock rule
        elif soft_mask and has_same_mold_valid:
            mask[0] = 0  # Early-training anti-idle soft mask
        return mask

    def get_ta_mask(self, engine: DESEngine, fel_empty: bool) -> np.ndarray:
        """Generate Discrete(3) mask for Transport Agent: [Hold, Urgent, Consol]."""
        st = engine.state
        mask = np.ones(3, dtype=np.int8)

        urgent_idx, _ = st.classify_factory_ready()
        urgent_batch, urgent_ratio = st.preview_load("urgent")
        consol_batch, _ = st.preview_load("consol")

        # Patch 1: Prevent empty urgent dispatch
        if len(urgent_batch) == 0:
            mask[1] = 0

        # Patch 2: Causal deduplication between Action 1 and Action 2
        if set(consol_batch) == set(urgent_batch):
            mask[2] = 0

        # Last-Truck Reservation: strictly require >= 1 InDegree == 0 item
        avail_trucks = int(np.sum(st.truck_state == TRUCK_FACTORY))
        if avail_trucks == 1 and st.has_unfinished_items():
            if mask[1] == 1 and not any(st.in_degree[i] == 0 for i in urgent_batch):
                mask[1] = 0
            if mask[2] == 1 and not any(st.in_degree[i] == 0 for i in consol_batch):
                mask[2] = 0

        # Full-load urgent forced dispatch: urgent items saturate a full truck
        if mask[1] == 1 and (
            urgent_ratio >= 1.0 - 1e-6 or len(urgent_idx) > len(urgent_batch)
        ):
            mask[0] = 0

        # Tail-order rule: no pool, in-prod, or uncured factory items remain
        rem_unfinished_prod = int(
            np.sum(
                (st.status == STATUS_POOL)
                | (st.status == STATUS_PROD)
                | ((st.status == STATUS_FACTORY) & (~st.is_cured))
            )
        )
        ready_inv = np.flatnonzero((st.status == STATUS_FACTORY) & st.is_cured)
        if (
            rem_unfinished_prod == 0
            and len(ready_inv) > 0
            and st.fits_in_one_truck(ready_inv)
            and (mask[1] == 1 or mask[2] == 1)
        ):
            mask[0] = 0

        if fel_empty and (mask[1] == 1 or mask[2] == 1):
            mask[0] = 0
        return mask

    def get_aa_mask(
        self, engine: DESEngine, fel_empty: bool, soft_mask: bool
    ) -> np.ndarray:
        """Generate Discrete(4) mask for Assembly Agent: [Idle, JIT, Unload, BufHoist]."""
        st = engine.state
        mask = np.zeros(4, dtype=np.int8)

        has_site_truck = bool(np.any(st.truck_state == TRUCK_SITE))
        mask[1] = 1 if st.select_best_jit_item() != -1 else 0
        mask[2] = 1 if (has_site_truck and st.site_buffer_free() > 0) else 0
        mask[3] = 1 if st.select_best_buf_item() != -1 else 0

        mask[0] = 1
        if fel_empty and np.any(mask[1:] == 1):
            mask[0] = 0
        elif soft_mask and (mask[1] == 1 or mask[3] == 1):
            mask[0] = 0
        return mask
