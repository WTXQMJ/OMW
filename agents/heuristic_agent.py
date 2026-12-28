"""Heuristic baseline agent operating strictly on local observations."""

import numpy as np

from agents.base_policy import BasePolicy


class HeuristicAgent(BasePolicy):
    """Rule-based baseline that only reads O_PA, O_TA, O_AA and action masks."""

    def __init__(self, k_window: int = 5) -> None:
        self.k_window = k_window

    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """Select a legal discrete action using only local observations."""
        if agent_id == "PA":
            return self.select_pa_action(obs, mask)
        if agent_id == "TA":
            return self.select_ta_action(obs, mask)
        if agent_id == "AA":
            return self.select_aa_action(obs, mask)
        raise ValueError(f"Unknown agent_id: {agent_id}")

    def select_pa_action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """Pick valid slot with minimum slack; break ties by mold_match == 1."""
        # 自动适配 legacy(27)/s_curve(28) 与 7 维 DAG 槽位扩展(42/43)
        slot_dim = 7 if len(obs) >= 7 + self.k_window * 7 else 4
        slots = obs[-self.k_window * slot_dim :].reshape(self.k_window, slot_dim)
        best_action = -1
        best_key = (float("inf"), 1, self.k_window + 1)

        for k in range(self.k_window):
            act = k + 1
            if mask[act] != 1:
                continue
            mold_match = float(slots[k, 1])
            slot_slack = float(slots[k, 3])
            key = (slot_slack, 0 if mold_match > 0.5 else 1, act)
            if key < best_key:
                best_key = key
                best_action = act

        if best_action != -1:
            return best_action
        assert mask[0] == 1, "PA has no legal action"
        return 0

    def select_ta_action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """Dispatch urgent when buffer is tight; consolidate when buffer allows."""
        urgent_load = float(obs[1])
        consol_load = float(obs[2])
        site_buf_free = float(obs[4])
        urgent_min_slack = float(obs[7])

        if site_buf_free <= 0.0:
            if mask[1] == 1 and (
                urgent_load >= 0.5 or urgent_min_slack <= 0.1 or mask[0] == 0
            ):
                return 1
            if mask[0] == 1:
                return 0
            if mask[1] == 1:
                return 1
            return 2

        if mask[2] == 1 and (consol_load >= 0.7 or urgent_min_slack <= 0.1):
            return 2
        if mask[1] == 1 and (urgent_load >= 0.7 or urgent_min_slack <= 0.1):
            return 1
        if mask[0] == 1:
            return 0
        if mask[1] == 1:
            return 1
        return 2

    def select_aa_action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """Prefer JIT truck hoist, then buffer hoist, then unload, then idle."""
        if mask[1] == 1:
            return 1
        if mask[3] == 1:
            return 3
        if mask[2] == 1:
            return 2
        assert mask[0] == 1, "AA has no legal action"
        return 0
