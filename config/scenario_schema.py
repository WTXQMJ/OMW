"""Pydantic 算例校验模型、JSON 存取与 26 块工程基准算例构造器。"""

from dataclasses import replace
import json
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator

from config.env_config import (
    CURE_TIME_DEFAULT,
    C_SITE_MAX_DEFAULT,
    EnvConfig,
    MAX_STEPS_MIN,
    MAX_STEPS_PER_ITEM,
    MAX_TIME_MULTIPLIER,
    M_BEDS,
    T_DEADLINE,
    T_HOIST_NORMAL,
    T_HOIST_SPECIAL,
    V_TOTAL,
)
from utils.dag_utils import validate_dag


VALID_COST_RATE_KEYS = frozenset(
    {
        "c_setup",
        "c_trip",
        "c_hold",
        "c_site_occ",
        "c_demurrage",
        "c_crane_idle",
        "c_starve",
        "starve_buf_h",
        "c_late",
        "c_late_cap",
        "total_prod_cost_ref",
        "fail_margin_ratio",
        "t_transit",
    }
)


class ItemSpec(BaseModel):
    """Static specification of a single precast concrete component."""

    item_id: int = Field(..., ge=0)
    spec_name: str
    is_special: bool
    mold_type: int = Field(..., ge=0)
    proc_time: float = Field(..., gt=0.0)
    cure_time: float = Field(default=CURE_TIME_DEFAULT, ge=0.0)
    hoist_time: float = Field(..., gt=0.0)
    volume: float = Field(..., gt=0.0)
    weight: float = Field(..., gt=0.0)
    due_date: float = Field(..., gt=0.0)


class ExtWindowSpec(BaseModel):
    """External background load unavailable window on a specific production bed."""

    t_start: float = Field(..., ge=0.0)
    t_end: float = Field(..., gt=0.0)
    bed_id: int = Field(..., ge=0)
    ext_mold_group: int = Field(default=-1)

    @model_validator(mode="after")
    def _check_interval(self) -> "ExtWindowSpec":
        if self.t_end <= self.t_start:
            raise ValueError(
                f"ExtWindow t_end ({self.t_end}) must be greater than t_start ({self.t_start})"
            )
        return self


class SiteCapEventSpec(BaseModel):
    """Scheduled change in site buffer capacity at a given timestamp (hours)."""

    timestamp: float = Field(..., ge=0.0)
    new_cap: int = Field(..., ge=0)


class ScenarioConfig(BaseModel):
    """OMW 环境初始化所需的完整算例定义与校验模型。"""

    model_config = ConfigDict(extra="ignore")

    name: str = "default_scenario"
    items: List[ItemSpec]
    edges: List[Tuple[int, int]] = Field(default_factory=list)
    mold_group_map: List[int]
    mold_group_totals: List[int]

    m_beds: int = Field(default=M_BEDS, ge=1)
    v_total: int = Field(default=V_TOTAL, ge=1)
    initial_site_cap: int = Field(default=C_SITE_MAX_DEFAULT, ge=0)
    site_cap_schedule: List[SiteCapEventSpec] = Field(default_factory=list)
    ext_windows: List[ExtWindowSpec] = Field(default_factory=list)
    t_deadline: float = Field(default=T_DEADLINE, gt=0.0)

    packing_mode: Literal["discrete_rules", "knapsack"] = "discrete_rules"
    truck_max_weight: float = Field(default=30000.0, gt=0.0)
    truck_max_volume: float = Field(default=20.0, gt=0.0)

    # 可选规模自适应参考量与 7 项经济费率覆盖（缺省继承 EnvConfig 默认值）
    total_prod_cost_ref: Optional[float] = Field(default=None, gt=0.0)
    c_late_cap: Optional[float] = Field(default=None, ge=0.0)
    c_site_max_ref: Optional[float] = Field(default=None, gt=0.0)
    c_inv_ref: Optional[float] = Field(default=None, gt=0.0)
    cost_rates: Optional[Dict[str, float]] = Field(default=None)

    @property
    def n_items(self) -> int:
        """返回算例构件总数 N。"""
        return len(self.items)

    def derived_max_time(self, multiplier: float = MAX_TIME_MULTIPLIER) -> float:
        """动态派生最大仿真时钟上限（默认 1.8 * t_deadline）。"""
        return float(self.t_deadline * multiplier)

    def derived_max_steps(
        self,
        min_steps: int = MAX_STEPS_MIN,
        steps_per_item: int = MAX_STEPS_PER_ITEM,
    ) -> int:
        """动态派生最大有效决策步数上限（默认 max(2000, 10 * N)）。"""
        return max(int(min_steps), int(steps_per_item) * len(self.items))

    @model_validator(mode="after")
    def _validate_scenario(self) -> "ScenarioConfig":
        n_items = len(self.items)
        if n_items == 0:
            raise ValueError("Scenario must contain at least one item")

        expected_ids = list(range(n_items))
        actual_ids = [item.item_id for item in self.items]
        if actual_ids != expected_ids:
            raise ValueError("Item IDs must be contiguous 0..N-1 in order")

        validate_dag(n_items, self.edges)

        n_mold_types = len(self.mold_group_map)
        n_mold_groups = len(self.mold_group_totals)
        if n_mold_types == 0 or n_mold_groups == 0:
            raise ValueError("mold_group_map and mold_group_totals must be non-empty")

        for grp_idx in self.mold_group_map:
            if not (0 <= grp_idx < n_mold_groups):
                raise ValueError(
                    f"mold_group_map entry {grp_idx} out of range [0, {n_mold_groups})"
                )

        for grp_id, total in enumerate(self.mold_group_totals):
            if total < 1:
                raise ValueError(f"Mold group {grp_id} must have >= 1 set, got {total}")

        for item in self.items:
            if not (0 <= item.mold_type < n_mold_types):
                raise ValueError(
                    f"Item {item.item_id} mold_type {item.mold_type} out of range [0, {n_mold_types})"
                )

        bed_windows: List[List[Tuple[float, float]]] = [[] for _ in range(self.m_beds)]
        for win in self.ext_windows:
            if not (0 <= win.bed_id < self.m_beds):
                raise ValueError(
                    f"ExtWindow bed_id {win.bed_id} out of range [0, {self.m_beds})"
                )
            bed_windows[win.bed_id].append((win.t_start, win.t_end))

        for bed_id, intervals in enumerate(bed_windows):
            intervals.sort()
            for i in range(1, len(intervals)):
                if intervals[i][0] < intervals[i - 1][1]:
                    raise ValueError(
                        f"Overlapping external windows on bed {bed_id}: "
                        f"{intervals[i - 1]} and {intervals[i]}"
                    )

        if self.cost_rates is not None:
            for rate_key, rate_val in self.cost_rates.items():
                if rate_key not in VALID_COST_RATE_KEYS:
                    raise ValueError(
                        f"Unknown cost_rates key '{rate_key}'; valid keys: {sorted(VALID_COST_RATE_KEYS)}"
                    )
                if float(rate_val) < 0.0:
                    raise ValueError(
                        f"cost_rates['{rate_key}'] must be non-negative, got {rate_val}"
                    )

        return self


def load_scenario_json(path: Union[str, Path]) -> ScenarioConfig:
    """从 UTF-8 JSON 文件加载并校验 ScenarioConfig。"""
    src = Path(path)
    with src.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return ScenarioConfig.model_validate(raw)


def save_scenario_json(scenario: ScenarioConfig, path: Union[str, Path]) -> Path:
    """将校验通过的 ScenarioConfig 保存为 UTF-8 JSON 文件。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        json.dump(scenario.model_dump(exclude_none=True), f, indent=2, ensure_ascii=False)
    return dst


def apply_scenario_cost_rates(
    env_cfg: EnvConfig, scenario: ScenarioConfig
) -> EnvConfig:
    """将算例物理规模、工期及可选费率无侵入注入新 EnvConfig 实例。"""
    updates: Dict[str, object] = {
        "m_beds": scenario.m_beds,
        "v_total": scenario.v_total,
        "c_site_max": scenario.initial_site_cap,
        "t_deadline": scenario.t_deadline,
    }
    if scenario.total_prod_cost_ref is not None:
        updates["total_prod_cost_ref"] = scenario.total_prod_cost_ref
    if scenario.c_late_cap is not None:
        updates["c_late_cap"] = scenario.c_late_cap
    if scenario.c_site_max_ref is not None:
        updates["c_site_max_ref"] = scenario.c_site_max_ref
    if scenario.c_inv_ref is not None:
        updates["c_inv_ref"] = scenario.c_inv_ref

    if scenario.cost_rates:
        for k, v in scenario.cost_rates.items():
            if k in VALID_COST_RATE_KEYS and hasattr(env_cfg, k):
                updates[k] = float(v)

    return replace(env_cfg, **updates)


def build_default_26_item_scenario() -> ScenarioConfig:
    """Construct the 26-item engineering benchmark defined in Spec Section 7.3."""
    concrete_density = 2450.0  # kg/m^3 for weight estimation
    items: List[ItemSpec] = []
    idx = 0

    def _add_item(
        spec_name: str,
        is_special: bool,
        mold_type: int,
        proc_days: float,
        volume: float,
        rebar_kg: float,
    ) -> int:
        nonlocal idx
        item_id = idx
        idx += 1
        items.append(
            ItemSpec(
                item_id=item_id,
                spec_name=spec_name,
                is_special=is_special,
                mold_type=mold_type,
                proc_time=proc_days * 24.0,
                cure_time=CURE_TIME_DEFAULT,
                hoist_time=T_HOIST_SPECIAL if is_special else T_HOIST_NORMAL,
                volume=volume,
                weight=volume * concrete_density + rebar_kg,
                due_date=T_DEADLINE,
            )
        )
        return item_id

    # Batch 1 (8 items): 1 special 9.5*3.35 + 7 special 9.5*2.0
    b1_ids = [_add_item("9.5*3.35", True, 0, 4.0, 9.45, 2198.81)]
    for _ in range(7):
        b1_ids.append(_add_item("9.5*2.0", True, 1, 3.0, 5.64, 1085.22))

    # Batch 2 (8 items): 1 special 9.4*2.75 + 7 normal 9.4*2.0
    b2_spec_id = _add_item("9.4*2.75", True, 2, 3.0, 7.84, 1901.11)
    b2_norm_ids = [
        _add_item("9.4*2.0", False, 3, 2.0, 5.70, 1098.95) for _ in range(7)
    ]

    # Batch 3 (4 items): 2 normal 2.8*2.0 (with manhole) + 2 normal 2.8*2.0 (without)
    b3_ids = [
        _add_item("2.8*2.0", False, 4, 1.5, 1.53, 332.62),
        _add_item("2.8*2.0", False, 4, 1.5, 1.53, 332.62),
        _add_item("2.8*2.0", False, 4, 1.5, 1.68, 246.64),
        _add_item("2.8*2.0", False, 4, 1.5, 1.68, 246.64),
    ]

    # Batch 4 (6 items): 1 special 9.4*2.75 + 5 normal 9.4*2.0
    b4_spec_id = _add_item("9.4*2.75", True, 2, 3.0, 7.76, 1878.92)
    b4_norm_ids = [
        _add_item("9.4*2.0", False, 3, 2.0, 5.64, 1085.22) for _ in range(5)
    ]

    # Layered DAG: Batch 1 -> Batch 2 (special -> normal) -> Batch 3 -> Batch 4 (special -> normal)
    edges: List[Tuple[int, int]] = []
    for u in b1_ids:
        edges.append((u, b2_spec_id))
    for v in b2_norm_ids:
        edges.append((b2_spec_id, v))
    for u in b2_norm_ids:
        for v in b3_ids:
            edges.append((u, v))
    for u in b3_ids:
        edges.append((u, b4_spec_id))
    for v in b4_norm_ids:
        edges.append((b4_spec_id, v))

    return ScenarioConfig(
        name="benchmark_26_items",
        items=items,
        edges=edges,
        mold_group_map=[0, 0, 1, 2, 3],
        mold_group_totals=[1, 1, 2, 2],
        m_beds=M_BEDS,
        v_total=V_TOTAL,
        initial_site_cap=C_SITE_MAX_DEFAULT,
        t_deadline=T_DEADLINE,
        packing_mode="discrete_rules",
    )
