"""双模式算例表格导入器、硬校验器与装配式建筑分层分跨参数化算例生成器。"""

import argparse
from collections import deque
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from config.env_config import (
    CURE_TIME_DEFAULT,
    C_CRANE_IDLE,
    C_DEMURRAGE,
    C_HOLD,
    C_LATE,
    C_LATE_CAP,
    C_SETUP,
    C_SITE_MAX_DEFAULT,
    C_SITE_OCC,
    C_TRIP,
    MAX_STEPS_MIN,
    MAX_STEPS_PER_ITEM,
    MAX_TIME_MULTIPLIER,
    M_BEDS,
    PROJECT_ROOT,
    SETUP_TIME,
    TOTAL_PROD_COST_REF,
    T_DEADLINE,
    T_HOIST_NORMAL,
    T_HOIST_SPECIAL,
    V_TOTAL,
)
from config.scenario_schema import (
    ExtWindowSpec,
    ItemSpec,
    ScenarioConfig,
    SiteCapEventSpec,
    VALID_COST_RATE_KEYS,
    build_default_26_item_scenario,
    save_scenario_json,
)


DEFAULT_SCENARIOS_DIR: Path = PROJECT_ROOT / "configs" / "scenarios"

DEFAULT_COST_RATES: Dict[str, float] = {
    "c_setup": C_SETUP,
    "c_trip": C_TRIP,
    "c_hold": C_HOLD,
    "c_site_occ": C_SITE_OCC,
    "c_demurrage": C_DEMURRAGE,
    "c_crane_idle": C_CRANE_IDLE,
    "c_late": round(C_LATE, 6),
    "c_late_cap": C_LATE_CAP,
    "total_prod_cost_ref": TOTAL_PROD_COST_REF,
}


class ScenarioValidationError(ValueError):
    """算例表格导入或参数化生成硬校验失败异常（携带精确表名与行号）。"""


def _is_blank(val: Any) -> bool:
    """判断单元格或字符串是否为空值。"""
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    s = str(val).strip()
    return s == "" or s.lower() in ("nan", "none", "null")


def _parse_bool(val: Any, default: bool = False) -> bool:
    """将表格布尔文本解析为 bool 值。"""
    if _is_blank(val):
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "是", "特种"):
        return True
    if s in ("0", "false", "no", "n", "否", "常规"):
        return False
    raise ValueError(f"无法解析布尔值: {val!r}")


def _parse_int_list(raw: Any, field_name: str, row_info: str) -> List[int]:
    """解析 JSON 列表或分号/逗号分隔的整数列表。"""
    if isinstance(raw, (list, tuple)):
        return [int(x) for x in raw]
    s = str(raw).strip()
    if s.startswith("["):
        arr = json.loads(s)
        return [int(x) for x in arr]
    if ":" in s:
        # 支持 0:1;1:2 形式的键值对按序展开
        pairs: Dict[int, int] = {}
        for part in s.replace(",", ";").split(";"):
            part = part.strip()
            if not part:
                continue
            k_str, v_str = part.split(":", 1)
            pairs[int(k_str.strip())] = int(v_str.strip())
        if not pairs or sorted(pairs.keys()) != list(range(len(pairs))):
            raise ScenarioValidationError(
                f"{row_info} '{field_name}' 字典键必须为从 0 开始的连续整数: {s}"
            )
        return [pairs[i] for i in range(len(pairs))]
    tokens = [t.strip() for t in s.replace(",", ";").split(";") if t.strip()]
    if not tokens:
        raise ScenarioValidationError(f"{row_info} '{field_name}' 不能为空")
    return [int(float(t)) for t in tokens]


def _parse_site_cap_schedule(raw: Any, row_info: str) -> List[SiteCapEventSpec]:
    """解析时变堆场容量计划（支持 JSON 列表或 't1:cap1;t2:cap2' 简写）。"""
    if _is_blank(raw):
        return []
    if isinstance(raw, list):
        return [SiteCapEventSpec.model_validate(x) for x in raw]
    s = str(raw).strip()
    if s.startswith("["):
        return [SiteCapEventSpec.model_validate(x) for x in json.loads(s)]
    events: List[SiteCapEventSpec] = []
    for seg in s.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        if ":" not in seg:
            raise ScenarioValidationError(
                f"{row_info} site_cap_schedule 格式错误 '{seg}'，应为 'timestamp:new_cap'"
            )
        t_str, c_str = seg.split(":", 1)
        events.append(
            SiteCapEventSpec(timestamp=float(t_str.strip()), new_cap=int(float(c_str.strip())))
        )
    return events


def _parse_ext_windows(raw: Any, row_info: str) -> List[ExtWindowSpec]:
    """解析外部负荷不可用窗口（支持 JSON 列表或 'start-end@bed;...' 简写）。"""
    if _is_blank(raw):
        return []
    if isinstance(raw, list):
        return [ExtWindowSpec.model_validate(x) for x in raw]
    s = str(raw).strip()
    if s.startswith("["):
        return [ExtWindowSpec.model_validate(x) for x in json.loads(s)]
    windows: List[ExtWindowSpec] = []
    for seg in s.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        if "@" not in seg or "-" not in seg:
            raise ScenarioValidationError(
                f"{row_info} ext_load_windows 格式错误 '{seg}'，应为 't_start-t_end@bed_id'"
            )
        span_part, bed_part = seg.split("@", 1)
        t0_str, t1_str = span_part.split("-", 1)
        windows.append(
            ExtWindowSpec(
                t_start=float(t0_str.strip()),
                t_end=float(t1_str.strip()),
                bed_id=int(float(bed_part.strip())),
                ext_mold_group=-1,
            )
        )
    return windows


def _read_sheets_from_source(
    source_path: Union[str, Path]
) -> Dict[str, List[Tuple[int, Dict[str, Any]]]]:
    """从 .xlsx 文件或 CSV 目录读取 3 张标准表，保留原始行号（表头为第 1 行）。"""
    src = Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"输入算例表格路径不存在: {src}")

    sheets: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}

    if src.is_dir():
        # 从同结构 CSV 目录读取 components.csv, project_config.csv, cost_rates.csv
        for sheet_name, required in (
            ("components", True),
            ("project_config", True),
            ("cost_rates", False),
        ):
            csv_file = src / f"{sheet_name}.csv"
            if not csv_file.exists():
                if required:
                    raise ScenarioValidationError(f"CSV 目录缺少必选文件: {csv_file}")
                sheets[sheet_name] = []
                continue
            rows: List[Tuple[int, Dict[str, Any]]] = []
            with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row_idx, row in enumerate(reader, start=2):
                    first_val = next(iter(row.values()), "")
                    if str(first_val).strip().startswith("#"):
                        continue
                    if all(_is_blank(v) for v in row.values()):
                        continue
                    cleaned = {str(k).strip(): v for k, v in row.items() if k is not None}
                    rows.append((row_idx, cleaned))
            sheets[sheet_name] = rows
        return sheets

    # 读取 .xlsx 工作簿（优先使用 openpyxl，缺失时回退 pandas）
    try:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(src, data_only=True)
        for sheet_name, required in (
            ("components", True),
            ("project_config", True),
            ("cost_rates", False),
        ):
            if sheet_name not in wb.sheetnames:
                if required:
                    raise ScenarioValidationError(
                        f"Excel 文件缺少必选 Sheet '{sheet_name}'（当前包含: {wb.sheetnames}）"
                    )
                sheets[sheet_name] = []
                continue
            ws = wb[sheet_name]
            all_rows = list(ws.iter_rows(values_only=True))
            if not all_rows:
                sheets[sheet_name] = []
                continue
            headers = [
                str(h).strip() if h is not None else f"_col_{i}"
                for i, h in enumerate(all_rows[0])
            ]
            parsed_rows: List[Tuple[int, Dict[str, Any]]] = []
            for row_idx, vals in enumerate(all_rows[1:], start=2):
                if vals is None or all(_is_blank(v) for v in vals):
                    continue
                if not _is_blank(vals[0]) and str(vals[0]).strip().startswith("#"):
                    continue
                row_dict = {headers[i]: vals[i] for i in range(min(len(headers), len(vals)))}
                parsed_rows.append((row_idx, row_dict))
            sheets[sheet_name] = parsed_rows
        return sheets
    except ImportError:
        pass

    try:
        import pandas as pd  # type: ignore

        xl = pd.ExcelFile(src)
        for sheet_name, required in (
            ("components", True),
            ("project_config", True),
            ("cost_rates", False),
        ):
            if sheet_name not in xl.sheet_names:
                if required:
                    raise ScenarioValidationError(
                        f"Excel 文件缺少必选 Sheet '{sheet_name}'（当前包含: {xl.sheet_names}）"
                    )
                sheets[sheet_name] = []
                continue
            df = xl.parse(sheet_name)
            parsed_rows = []
            for idx, series in df.iterrows():
                row_idx = int(idx) + 2
                row_dict = {str(k).strip(): v for k, v in series.to_dict().items()}
                if all(_is_blank(v) for v in row_dict.values()):
                    continue
                first_val = next(iter(row_dict.values()), "")
                if str(first_val).strip().startswith("#"):
                    continue
                parsed_rows.append((row_idx, row_dict))
            sheets[sheet_name] = parsed_rows
        return sheets
    except ImportError as exc:
        raise RuntimeError(
            "当前环境未安装 openpyxl 或 pandas，无法直接读取 .xlsx；"
            "请改传包含 components.csv 与 project_config.csv 的 CSV 目录路径。"
        ) from exc


def _kahn_acyclic_check(
    n_items: int,
    edges: Sequence[Tuple[int, int]],
    id_to_row: Dict[int, int],
) -> List[int]:
    """执行 Kahn 拓扑排序硬校验，若存在环路则精确报错涉及的构件 ID 与表格行号。"""
    adj: List[List[int]] = [[] for _ in range(n_items)]
    in_deg = [0] * n_items
    seen = set()
    for u, v in edges:
        if u == v:
            row_no = id_to_row.get(v, -1)
            raise ScenarioValidationError(
                f"[Sheet 'components' Row {row_no}] 构件 item_id={v} 存在自环前置依赖 ({u} -> {v})"
            )
        if (u, v) not in seen:
            seen.add((u, v))
            adj[u].append(v)
            in_deg[v] += 1

    queue = deque(sorted(i for i in range(n_items) if in_deg[i] == 0))
    topo: List[int] = []
    while queue:
        u = queue.popleft()
        topo.append(u)
        for v in sorted(adj[u]):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)

    if len(topo) != n_items:
        cycle_nodes = [i for i in range(n_items) if in_deg[i] > 0]
        detail = ", ".join(
            f"item_id={i}(Row {id_to_row.get(i, '?')})" for i in cycle_nodes[:12]
        )
        raise ScenarioValidationError(
            f"[Sheet 'components'] DAG 拓扑存在有向环路（共 {len(cycle_nodes)} 个节点受阻）: {detail}"
        )
    return topo


def _infer_cpm_due_dates(
    topo_order: Sequence[int],
    edges: Sequence[Tuple[int, int]],
    durations: np.ndarray,
    raw_due_dates: List[Optional[float]],
    t_deadline: float,
    id_to_row: Dict[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """按 DAG 关键路径逆向 CPM 推导 latest_start 与缺省 due_date。"""
    n_items = len(topo_order)
    children: List[List[int]] = [[] for _ in range(n_items)]
    for u, v in edges:
        children[u].append(v)

    latest_finish = np.array(
        [float(d) if d is not None else float(t_deadline) for d in raw_due_dates],
        dtype=np.float64,
    )
    latest_start = np.zeros(n_items, dtype=np.float64)

    for u in reversed(topo_order):
        if children[u]:
            min_child_ls = min(float(latest_start[c]) for c in children[u])
            if raw_due_dates[u] is None:
                latest_finish[u] = min(latest_finish[u], min_child_ls)
        latest_start[u] = latest_finish[u] - float(durations[u])
        if latest_finish[u] <= 0.0:
            row_no = id_to_row.get(u, -1)
            raise ScenarioValidationError(
                f"[Sheet 'components' Row {row_no}] 构件 item_id={u} 反推 due_date={latest_finish[u]:.2f} <= 0，"
                f"说明全局工期 t_deadline={t_deadline} 小于 DAG 关键路径最低工时需求"
            )

    return latest_start, np.round(latest_finish, 4)


def validate_scenario_hard(scenario: ScenarioConfig) -> Dict[str, Any]:
    """对 ScenarioConfig 执行完整工程物理硬校验并返回派生边界摘要。"""
    n_items = len(scenario.items)
    id_to_row = {it.item_id: it.item_id + 2 for it in scenario.items}
    topo = _kahn_acyclic_check(n_items, scenario.edges, id_to_row)

    for it in scenario.items:
        grp = scenario.mold_group_map[it.mold_type]
        inv = scenario.mold_group_totals[grp]
        if inv < 1:
            raise ScenarioValidationError(
                f"构件 item_id={it.item_id} 引用的模具组 G{grp} (mold_type={it.mold_type}) 库存为 {inv} < 1"
            )
        if scenario.packing_mode == "knapsack":
            if it.weight > scenario.truck_max_weight + 1e-6:
                raise ScenarioValidationError(
                    f"构件 item_id={it.item_id} 重量 {it.weight:.2f} kg 超过单车最大载重 {scenario.truck_max_weight:.2f} kg"
                )
            if it.volume > scenario.truck_max_volume + 1e-6:
                raise ScenarioValidationError(
                    f"构件 item_id={it.item_id} 体积 {it.volume:.3f} m^3 超过单车最大容积 {scenario.truck_max_volume:.3f} m^3"
                )

    # 校验外部负荷窗口下至少存在 1 条产线具备容纳最长构件生产周期的连续可用窗口
    max_horizon = scenario.derived_max_time(MAX_TIME_MULTIPLIER)
    bed_max_gaps: List[float] = []
    for b in range(scenario.m_beds):
        wins = sorted(
            [(w.t_start, w.t_end) for w in scenario.ext_windows if w.bed_id == b]
        )
        if not wins:
            bed_max_gaps.append(float("inf"))
            continue
        cur_t = 0.0
        best_gap = 0.0
        for t0, t1 in wins:
            best_gap = max(best_gap, max(0.0, t0 - cur_t))
            cur_t = max(cur_t, t1)
        best_gap = max(best_gap, max(0.0, max_horizon - cur_t))
        bed_max_gaps.append(best_gap)

    global_max_gap = max(bed_max_gaps) if bed_max_gaps else float("inf")
    for it in scenario.items:
        req_bed_dt = float(it.proc_time) + SETUP_TIME
        if req_bed_dt > global_max_gap + 1e-9:
            raise ScenarioValidationError(
                f"构件 item_id={it.item_id} 台位占用时长 {req_bed_dt:.2f}h 超过所有产线最大外部窗口可用间隙 {global_max_gap:.2f}h"
            )

    return {
        "n_items": n_items,
        "topo_length": len(topo),
        "max_time": scenario.derived_max_time(MAX_TIME_MULTIPLIER),
        "max_steps": scenario.derived_max_steps(MAX_STEPS_MIN, MAX_STEPS_PER_ITEM),
    }


def import_scenario_from_tables(source_path: Union[str, Path]) -> ScenarioConfig:
    """从 3-Sheet Excel 文件或同结构 CSV 目录导入并构建校验通过的 ScenarioConfig。"""
    sheets = _read_sheets_from_source(source_path)

    # 1. 解析 project_config 键值表
    proj_kv: Dict[str, Tuple[int, Any]] = {}
    for row_no, row in sheets["project_config"]:
        k_raw = row.get("key", row.get("param", row.get("name", "")))
        v_raw = row.get("value", row.get("val", ""))
        if _is_blank(k_raw):
            continue
        proj_kv[str(k_raw).strip()] = (row_no, v_raw)

    def _req_proj(keys: Sequence[str], label: str) -> Tuple[int, Any]:
        for k in keys:
            if k in proj_kv and not _is_blank(proj_kv[k][1]):
                return proj_kv[k]
        raise ScenarioValidationError(
            f"[Sheet 'project_config'] 缺少必填配置项 '{label}'（支持键名: {list(keys)}）"
        )

    def _opt_proj(keys: Sequence[str], default: Any) -> Tuple[int, Any]:
        for k in keys:
            if k in proj_kv and not _is_blank(proj_kv[k][1]):
                return proj_kv[k]
        return (-1, default)

    _, sc_name_raw = _req_proj(("scenario_name", "name"), "scenario_name")
    r_dl, dl_raw = _req_proj(("t_deadline", "deadline"), "t_deadline")
    r_beds, beds_raw = _req_proj(("num_beds", "m_beds"), "num_beds")
    r_molds, molds_raw = _req_proj(
        ("mold_inventory", "mold_group_totals"), "mold_inventory"
    )

    try:
        t_deadline = float(dl_raw)
        if t_deadline <= 0.0:
            raise ValueError
    except ValueError as exc:
        raise ScenarioValidationError(
            f"[Sheet 'project_config' Row {r_dl}] t_deadline 必须为正数，当前值: {dl_raw!r}"
        ) from exc

    try:
        num_beds = int(float(beds_raw))
        if num_beds < 1:
            raise ValueError
    except ValueError as exc:
        raise ScenarioValidationError(
            f"[Sheet 'project_config' Row {r_beds}] num_beds 必须 >= 1，当前值: {beds_raw!r}"
        ) from exc

    mold_group_totals = _parse_int_list(
        molds_raw, "mold_inventory", f"[Sheet 'project_config' Row {r_molds}]"
    )
    for g_idx, g_tot in enumerate(mold_group_totals):
        if g_tot < 1:
            raise ScenarioValidationError(
                f"[Sheet 'project_config' Row {r_molds}] 模具组 {g_idx} 库存必须 >= 1，当前值: {g_tot}"
            )

    r_map, map_raw = _opt_proj(("mold_group_map",), None)
    if map_raw is not None:
        mold_group_map = _parse_int_list(
            map_raw, "mold_group_map", f"[Sheet 'project_config' Row {r_map}]"
        )
    else:
        mold_group_map = list(range(len(mold_group_totals)))

    _, trucks_raw = _opt_proj(("num_trucks", "v_total"), V_TOTAL)
    _, w_max_raw = _opt_proj(("truck_max_weight",), 30000.0)
    _, v_max_raw = _opt_proj(("truck_max_vol", "truck_max_volume"), 20.0)
    _, transit_raw = _opt_proj(("nominal_transit_time", "t_transit"), 0.0)
    _, init_cap_raw = _opt_proj(("initial_site_cap",), C_SITE_MAX_DEFAULT)
    r_sched, sched_raw = _opt_proj(("site_cap_schedule",), None)
    r_ext, ext_raw = _opt_proj(("ext_load_windows", "ext_windows"), None)
    _, pack_raw = _opt_proj(("packing_mode",), "knapsack")

    num_trucks = int(float(trucks_raw))
    truck_max_weight = float(w_max_raw)
    truck_max_vol = float(v_max_raw)
    nominal_transit_time = float(transit_raw)
    initial_site_cap = int(float(init_cap_raw))
    packing_mode = str(pack_raw).strip()
    if packing_mode not in ("discrete_rules", "knapsack"):
        raise ScenarioValidationError(
            f"[Sheet 'project_config'] packing_mode 仅支持 'knapsack' 或 'discrete_rules'，当前: {packing_mode}"
        )

    site_cap_schedule = _parse_site_cap_schedule(
        sched_raw, f"[Sheet 'project_config' Row {r_sched}]"
    )
    ext_windows = _parse_ext_windows(
        ext_raw, f"[Sheet 'project_config' Row {r_ext}]"
    )

    # 2. 解析可选 cost_rates 表（缺省项自动继承 base_26 基准费率）
    merged_rates: Dict[str, float] = dict(DEFAULT_COST_RATES)
    if nominal_transit_time > 0.0:
        merged_rates["t_transit"] = nominal_transit_time

    for row_no, row in sheets.get("cost_rates", []):
        rk = row.get("rate_name", row.get("key", row.get("name", "")))
        rv = row.get("value", row.get("rate", ""))
        if _is_blank(rk) or _is_blank(rv):
            continue
        key_str = str(rk).strip()
        if key_str not in VALID_COST_RATE_KEYS:
            raise ScenarioValidationError(
                f"[Sheet 'cost_rates' Row {row_no}] 未知费率项 '{key_str}'，合法项: {sorted(VALID_COST_RATE_KEYS)}"
            )
        val_f = float(rv)
        if val_f < 0.0:
            raise ScenarioValidationError(
                f"[Sheet 'cost_rates' Row {row_no}] 费率 '{key_str}' 不能为负数: {val_f}"
            )
        merged_rates[key_str] = val_f

    # 3. 解析 components 构件表并执行逐行硬校验
    comp_rows = sheets["components"]
    if not comp_rows:
        raise ScenarioValidationError("[Sheet 'components'] 构件表为空，至少需要 1 行有效构件")

    req_cols = ("item_id", "mold_type", "proc_time", "cure_time", "volume", "weight", "predecessors")
    first_headers = set(comp_rows[0][1].keys())
    missing_cols = [c for c in req_cols if c not in first_headers]
    if missing_cols:
        raise ScenarioValidationError(
            f"[Sheet 'components' Row 1] 缺少必填表头列: {missing_cols}"
        )

    raw_items: List[Dict[str, Any]] = []
    id_to_row: Dict[int, int] = {}
    pred_map: Dict[int, List[Tuple[int, int]]] = {}

    for row_no, row in comp_rows:
        for col in ("item_id", "mold_type", "proc_time", "cure_time", "volume", "weight"):
            if _is_blank(row.get(col)):
                raise ScenarioValidationError(
                    f"[Sheet 'components' Row {row_no}] 必填列 '{col}' 不能为空"
                )
        try:
            item_id = int(float(row["item_id"]))
            mold_type = int(float(row["mold_type"]))
            proc_time = float(row["proc_time"])
            cure_time = float(row["cure_time"])
            volume = float(row["volume"])
            weight = float(row["weight"])
        except ValueError as exc:
            raise ScenarioValidationError(
                f"[Sheet 'components' Row {row_no}] 数值格式错误: {exc}"
            ) from exc

        if item_id in id_to_row:
            raise ScenarioValidationError(
                f"[Sheet 'components' Row {row_no}] item_id={item_id} 与第 {id_to_row[item_id]} 行重复"
            )
        id_to_row[item_id] = row_no

        if not (0 <= mold_type < len(mold_group_map)):
            raise ScenarioValidationError(
                f"[Sheet 'components' Row {row_no}] item_id={item_id} 的 mold_type={mold_type} 超出模具映射范围 [0, {len(mold_group_map)})"
            )
        grp_id = mold_group_map[mold_type]
        if mold_group_totals[grp_id] < 1:
            raise ScenarioValidationError(
                f"[Sheet 'components' Row {row_no}] item_id={item_id} 所需模具组 G{grp_id} 库存 < 1"
            )

        if proc_time <= 0.0 or cure_time < 0.0 or volume <= 0.0 or weight <= 0.0:
            raise ScenarioValidationError(
                f"[Sheet 'components' Row {row_no}] item_id={item_id} 工时/体积/重量必须为正（cure_time >= 0）"
            )

        if packing_mode == "knapsack":
            if weight > truck_max_weight + 1e-6:
                raise ScenarioValidationError(
                    f"[Sheet 'components' Row {row_no}] item_id={item_id} 重量 {weight} > 单车载重上限 {truck_max_weight}"
                )
            if volume > truck_max_vol + 1e-6:
                raise ScenarioValidationError(
                    f"[Sheet 'components' Row {row_no}] item_id={item_id} 体积 {volume} > 单车容积上限 {truck_max_vol}"
                )

        is_special = _parse_bool(row.get("is_special"), default=False)
        spec_name = (
            str(row["spec_name"]).strip()
            if not _is_blank(row.get("spec_name"))
            else f"Type_M{mold_type}"
        )
        hoist_time = (
            float(row["hoist_time"])
            if not _is_blank(row.get("hoist_time"))
            else (T_HOIST_SPECIAL if is_special else T_HOIST_NORMAL)
        )
        due_opt: Optional[float] = (
            float(row["due_date"]) if not _is_blank(row.get("due_date")) else None
        )
        if due_opt is not None and due_opt <= 0.0:
            raise ScenarioValidationError(
                f"[Sheet 'components' Row {row_no}] item_id={item_id} 的 due_date 必须 > 0"
            )

        preds_raw = row.get("predecessors")
        preds: List[Tuple[int, int]] = []
        if not _is_blank(preds_raw):
            for tok in str(preds_raw).replace(",", ";").split(";"):
                tok = tok.strip()
                if not tok:
                    continue
                try:
                    p_id = int(float(tok))
                except ValueError as exc:
                    raise ScenarioValidationError(
                        f"[Sheet 'components' Row {row_no}] predecessors 含非法整数 '{tok}'"
                    ) from exc
                preds.append((p_id, row_no))
        pred_map[item_id] = preds

        raw_items.append(
            {
                "item_id": item_id,
                "spec_name": spec_name,
                "is_special": is_special,
                "mold_type": mold_type,
                "proc_time": proc_time,
                "cure_time": cure_time,
                "hoist_time": hoist_time,
                "volume": volume,
                "weight": weight,
                "due_date": due_opt,
            }
        )

    raw_items.sort(key=lambda d: d["item_id"])
    n_items = len(raw_items)
    expected_ids = list(range(n_items))
    actual_ids = [d["item_id"] for d in raw_items]
    if actual_ids != expected_ids:
        bad_id = next(a for idx, a in enumerate(actual_ids) if a != idx)
        raise ScenarioValidationError(
            f"[Sheet 'components' Row {id_to_row[bad_id]}] item_id 必须为从 0 开始的连续整数 0..{n_items - 1}"
        )

    edges: List[Tuple[int, int]] = []
    for v_id, p_list in pred_map.items():
        for u_id, r_no in p_list:
            if u_id not in id_to_row:
                raise ScenarioValidationError(
                    f"[Sheet 'components' Row {r_no}] item_id={v_id} 引用了不存在的前置构件 item_id={u_id}"
                )
            edges.append((u_id, v_id))

    topo_order = _kahn_acyclic_check(n_items, edges, id_to_row)
    durations = np.array(
        [
            d["proc_time"] + d["cure_time"] + d["hoist_time"] + nominal_transit_time
            for d in raw_items
        ],
        dtype=np.float64,
    )
    _, inferred_due = _infer_cpm_due_dates(
        topo_order=topo_order,
        edges=edges,
        durations=durations,
        raw_due_dates=[d["due_date"] for d in raw_items],
        t_deadline=t_deadline,
        id_to_row=id_to_row,
    )

    item_specs = [
        ItemSpec(
            item_id=d["item_id"],
            spec_name=d["spec_name"],
            is_special=d["is_special"],
            mold_type=d["mold_type"],
            proc_time=d["proc_time"],
            cure_time=d["cure_time"],
            hoist_time=d["hoist_time"],
            volume=d["volume"],
            weight=d["weight"],
            due_date=float(inferred_due[i]),
        )
        for i, d in enumerate(raw_items)
    ]

    max_cap_seen = max(
        [initial_site_cap] + [ev.new_cap for ev in site_cap_schedule]
    )
    scenario = ScenarioConfig(
        name=str(sc_name_raw).strip(),
        items=item_specs,
        edges=edges,
        mold_group_map=mold_group_map,
        mold_group_totals=mold_group_totals,
        m_beds=num_beds,
        v_total=num_trucks,
        initial_site_cap=initial_site_cap,
        site_cap_schedule=site_cap_schedule,
        ext_windows=ext_windows,
        t_deadline=t_deadline,
        packing_mode=packing_mode,  # type: ignore[arg-type]
        truck_max_weight=truck_max_weight,
        truck_max_volume=truck_max_vol,
        total_prod_cost_ref=merged_rates.get("total_prod_cost_ref"),
        c_late_cap=merged_rates.get("c_late_cap"),
        c_site_max_ref=float(max(max_cap_seen, 1)),
        c_inv_ref=float(max(6, round(n_items * 0.5))),
        cost_rates=merged_rates,
    )
    validate_scenario_hard(scenario)
    return scenario


def generate_mini_6_scenario(name: str = "mini_6") -> ScenarioConfig:
    """生成 6 块双跨极小确定性自证算例（覆盖模具组竞争、拼车与堆场缩容）。"""
    items = [
        ItemSpec(
            item_id=0,
            spec_name="Col-A",
            is_special=True,
            mold_type=0,
            proc_time=24.0,
            cure_time=24.0,
            hoist_time=0.75,
            volume=5.5,
            weight=13500.0,
            due_date=140.0,
        ),
        ItemSpec(
            item_id=1,
            spec_name="Col-B",
            is_special=True,
            mold_type=1,
            proc_time=20.0,
            cure_time=24.0,
            hoist_time=0.75,
            volume=4.8,
            weight=11800.0,
            due_date=148.0,
        ),
        ItemSpec(
            item_id=2,
            spec_name="Beam-A",
            is_special=False,
            mold_type=2,
            proc_time=16.0,
            cure_time=24.0,
            hoist_time=0.5,
            volume=4.2,
            weight=10200.0,
            due_date=180.0,
        ),
        ItemSpec(
            item_id=3,
            spec_name="Beam-B",
            is_special=False,
            mold_type=2,
            proc_time=16.0,
            cure_time=24.0,
            hoist_time=0.5,
            volume=4.2,
            weight=10200.0,
            due_date=186.0,
        ),
        ItemSpec(
            item_id=4,
            spec_name="Slab-A",
            is_special=False,
            mold_type=3,
            proc_time=12.0,
            cure_time=24.0,
            hoist_time=0.4,
            volume=2.2,
            weight=5400.0,
            due_date=216.0,
        ),
        ItemSpec(
            item_id=5,
            spec_name="Slab-B",
            is_special=False,
            mold_type=3,
            proc_time=12.0,
            cure_time=24.0,
            hoist_time=0.4,
            volume=2.2,
            weight=5400.0,
            due_date=216.0,
        ),
    ]
    edges: List[Tuple[int, int]] = [(0, 2), (0, 3), (1, 3), (2, 4), (3, 5)]
    scenario = ScenarioConfig(
        name=name,
        items=items,
        edges=edges,
        mold_group_map=[0, 0, 1, 2],
        mold_group_totals=[1, 1, 2],
        m_beds=2,
        v_total=4,
        initial_site_cap=2,
        site_cap_schedule=[SiteCapEventSpec(timestamp=120.0, new_cap=1)],
        ext_windows=[],
        t_deadline=216.0,
        packing_mode="knapsack",
        truck_max_weight=30000.0,
        truck_max_volume=20.0,
        total_prod_cost_ref=120000.0,
        c_late_cap=60000.0,
        c_site_max_ref=2.0,
        c_inv_ref=6.0,
    )
    validate_scenario_hard(scenario)
    return scenario


def generate_parametric_scenario(
    target_n_items: int,
    name: Optional[str] = None,
    seed: int = 42,
    deadline_tightness: float = 1.0,
    exact_n: bool = False,
) -> ScenarioConfig:
    """按装配式建筑“标准层 × 柱→梁→板/楼梯”分层分跨拓扑生成工程算例。"""
    if target_n_items <= 6:
        return generate_mini_6_scenario(name=name or "mini_6")

    rng = np.random.default_rng(seed)
    # 标准层结构：2 跨 × (2 柱 + 2 梁 + 3 板) + 1 核心筒楼梯 = 15 块/层（允许按整标准层自然取整）
    n_bays = 2 if target_n_items <= 90 else 3
    slabs_per_bay = 3
    items_per_floor = n_bays * (2 + 2 + slabs_per_bay) + 1
    n_floors = max(1, int(round(float(target_n_items) / float(items_per_floor))))

    raw_records: List[Dict[str, Any]] = []
    edges: List[Tuple[int, int]] = []
    prev_floor_bay_anchors: Dict[int, List[int]] = {}
    prev_stair_id: Optional[int] = None

    def _new_item(
        spec_prefix: str,
        is_special: bool,
        mold_type: int,
        proc_base: float,
        vol_base: float,
        weight_base: float,
        floor_idx: int,
    ) -> int:
        idx = len(raw_records)
        jitter = float(rng.uniform(0.95, 1.05))
        vol = round(vol_base * jitter, 2)
        wt = round(weight_base * jitter, 1)
        proc = round(proc_base * float(rng.choice([0.95, 1.0, 1.05])), 1)
        raw_records.append(
            {
                "item_id": idx,
                "spec_name": f"F{floor_idx + 1}_{spec_prefix}",
                "is_special": is_special,
                "mold_type": mold_type,
                "proc_time": proc,
                "cure_time": CURE_TIME_DEFAULT,
                "hoist_time": T_HOIST_SPECIAL if is_special else T_HOIST_NORMAL,
                "volume": min(vol, 18.0),
                "weight": min(wt, 28000.0),
                "floor_idx": floor_idx,
            }
        )
        return idx

    for f in range(n_floors):
        bay_cols: Dict[int, List[int]] = {}
        bay_beams: Dict[int, List[int]] = {}
        curr_anchors: Dict[int, List[int]] = {}

        # 1. 各跨竖向预制柱（mold_type 0/1 共用可调柱模组 G0）
        for b in range(n_bays):
            c0 = _new_item(f"B{b + 1}_ColA", True, 0, 42.0, 5.4, 13600.0, f)
            c1 = _new_item(f"B{b + 1}_ColB", True, 1, 38.0, 4.9, 12300.0, f)
            bay_cols[b] = [c0, c1]
            if f > 0 and b in prev_floor_bay_anchors:
                for anc in prev_floor_bay_anchors[b]:
                    edges.append((anc, c0))
                    edges.append((anc, c1))

        # 2. 各跨水平主次梁（mold_type 2/3 共用可调梁模组 G1，含跨间连续支撑）
        for b in range(n_bays):
            bm0 = _new_item(f"B{b + 1}_BeamMain", False, 2, 32.0, 4.3, 10800.0, f)
            bm1 = _new_item(f"B{b + 1}_BeamSec", False, 3, 28.0, 3.7, 9300.0, f)
            bay_beams[b] = [bm0, bm1]
            for col_id in bay_cols[b]:
                edges.append((col_id, bm0))
                edges.append((col_id, bm1))
            if b > 0:
                edges.append((bay_cols[b - 1][1], bm0))

        # 3. 各跨预制叠合板（mold_type 4 -> 板模组 G2）与核心筒楼梯（mold_type 5 -> 楼梯模组 G3）
        for b in range(n_bays):
            bm0, bm1 = bay_beams[b]
            slabs: List[int] = []
            for s_idx in range(slabs_per_bay):
                sl = _new_item(f"B{b + 1}_Slab{s_idx + 1}", False, 4, 20.0, 2.1, 5200.0, f)
                slabs.append(sl)
                if s_idx == 0:
                    edges.append((bm0, sl))
                elif s_idx == slabs_per_bay - 1:
                    edges.append((bm1, sl))
                else:
                    edges.append((bm0, sl))
                    edges.append((bm1, sl))
            # 主次框架梁完工后即可解锁下一层同跨竖向柱吊装，叠合板在同层并行铺设
            curr_anchors[b] = [bm0, bm1]

        stair_id = _new_item("Core_Stair", False, 5, 26.0, 2.8, 7000.0, f)
        edges.append((bay_beams[0][0], stair_id))
        if prev_stair_id is not None:
            edges.append((prev_stair_id, stair_id))
        prev_stair_id = stair_id
        prev_floor_bay_anchors = curr_anchors

    # 可选精确块数裁剪或屋面女儿墙补齐
    if exact_n and len(raw_records) != target_n_items:
        if len(raw_records) > target_n_items:
            raw_records = raw_records[:target_n_items]
            edges = [(u, v) for (u, v) in edges if u < target_n_items and v < target_n_items]
        else:
            top_anchor = raw_records[-1]["item_id"]
            while len(raw_records) < target_n_items:
                roof_id = _new_item("Roof_Parapet", False, 4, 18.0, 1.9, 4700.0, n_floors - 1)
                edges.append((top_anchor, roof_id))

    actual_n = len(raw_records)
    resolved_name = name if name else f"scale_{actual_n}"

    # 按工程比例匹配台位数、模具组库存、车队规模与工期
    if actual_n <= 35:
        m_beds = 2
        mold_group_totals = [1, 2, 2, 1]
    elif actual_n <= 80:
        m_beds = 3
        mold_group_totals = [2, 2, 3, 1]
    elif actual_n <= 140:
        m_beds = 4
        mold_group_totals = [2, 3, 4, 2]
    else:
        m_beds = 5
        mold_group_totals = [3, 3, 5, 2]

    mold_group_map = [0, 0, 1, 1, 2, 3]
    v_total = max(4, min(24, int(round(actual_n / 5.0))))
    initial_site_cap = max(4, min(10, m_beds * 2))

    total_proc_h = sum(float(r["proc_time"]) for r in raw_records)
    total_hoist_h = sum(float(r["hoist_time"]) for r in raw_records)
    workload_est = (
        (total_proc_h + actual_n * 0.45 * SETUP_TIME) / float(m_beds)
        + CURE_TIME_DEFAULT
        + total_hoist_h * 0.65
        + n_floors * 24.0
    )

    # 计算正向 DAG 关键路径理论最短工期下界，确保 t_deadline 严格大于关键路径总工时
    id_to_row = {i: i + 2 for i in range(actual_n)}
    topo = _kahn_acyclic_check(actual_n, edges, id_to_row)
    durations = np.array(
        [r["proc_time"] + r["cure_time"] + r["hoist_time"] for r in raw_records],
        dtype=np.float64,
    )
    earliest_finish = durations.copy()
    preds_by_node: List[List[int]] = [[] for _ in range(actual_n)]
    for u, v in edges:
        preds_by_node[v].append(u)
    for u in topo:
        if preds_by_node[u]:
            earliest_finish[u] = max(float(earliest_finish[p]) for p in preds_by_node[u]) + float(durations[u])
    cpm_min_h = float(np.max(earliest_finish))

    est_makespan = max(workload_est, cpm_min_h)
    tight = max(0.3, min(1.15, float(deadline_tightness)))
    t_deadline = float(np.ceil((est_makespan * 1.25 / tight) / 24.0) * 24.0)

    # 仅在无后继的末端构件锚定楼层目标交期，其余构件置 None 由逆向 CPM 精确反推 due_date
    out_deg = [0] * actual_n
    for u, _ in edges:
        out_deg[u] += 1
    sink_due_list: List[Optional[float]] = []
    for i, r in enumerate(raw_records):
        if out_deg[i] == 0:
            f_ratio = 0.50 + 0.50 * float(r["floor_idx"] + 1) / float(max(n_floors, 1))
            sink_due_list.append(round(max(float(earliest_finish[i]) * 1.15, t_deadline * f_ratio), 2))
        else:
            sink_due_list.append(None)

    _, cpm_due = _infer_cpm_due_dates(
        topo_order=topo,
        edges=edges,
        durations=durations,
        raw_due_dates=sink_due_list,
        t_deadline=t_deadline,
        id_to_row=id_to_row,
    )

    items = [
        ItemSpec(
            item_id=r["item_id"],
            spec_name=r["spec_name"],
            is_special=r["is_special"],
            mold_type=r["mold_type"],
            proc_time=r["proc_time"],
            cure_time=r["cure_time"],
            hoist_time=r["hoist_time"],
            volume=r["volume"],
            weight=r["weight"],
            due_date=float(max(cpm_due[i], durations[i] + 24.0)),
        )
        for i, r in enumerate(raw_records)
    ]

    site_cap_schedule = [
        SiteCapEventSpec(
            timestamp=round(t_deadline * 0.35, 1),
            new_cap=max(2, initial_site_cap // 2),
        ),
        SiteCapEventSpec(
            timestamp=round(t_deadline * 0.70, 1),
            new_cap=max(3, initial_site_cap - 1),
        ),
    ]
    ext_windows = [
        ExtWindowSpec(
            t_start=round(t_deadline * 0.25, 1),
            t_end=round(t_deadline * 0.25 + 48.0, 1),
            bed_id=m_beds - 1,
            ext_mold_group=-1,
        )
    ]

    scale_ratio = float(actual_n) / 26.0
    total_prod_ref = round(TOTAL_PROD_COST_REF * scale_ratio, 2)
    c_late_cap_scaled = round(C_LATE_CAP * scale_ratio, 2)

    scenario = ScenarioConfig(
        name=resolved_name,
        items=items,
        edges=edges,
        mold_group_map=mold_group_map,
        mold_group_totals=mold_group_totals,
        m_beds=m_beds,
        v_total=v_total,
        initial_site_cap=initial_site_cap,
        site_cap_schedule=site_cap_schedule,
        ext_windows=ext_windows,
        t_deadline=t_deadline,
        packing_mode="knapsack",
        truck_max_weight=30000.0,
        truck_max_volume=20.0,
        total_prod_cost_ref=total_prod_ref,
        c_late_cap=c_late_cap_scaled,
        c_site_max_ref=float(initial_site_cap),
        c_inv_ref=float(max(10, int(round(actual_n * 0.5)))),
    )
    validate_scenario_hard(scenario)
    return scenario


def export_blank_template(xlsx_path: Union[str, Path]) -> Path:
    """导出带字段注释与 6 块示例构件的 scenario_template.xlsx（无 openpyxl 时优雅降级为 CSV 目录）。"""
    target = Path(xlsx_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mini = generate_mini_6_scenario()

    comp_headers = [
        "item_id",
        "spec_name",
        "is_special",
        "mold_type",
        "proc_time",
        "cure_time",
        "hoist_time",
        "volume",
        "weight",
        "predecessors",
        "due_date",
        "comment",
    ]
    comp_comment_row = [
        "# 必填:0..N-1连续整数",
        "选填:规格名",
        "选填:True/False",
        "必填:模具子规格索引",
        "必填:台位加工h(>0)",
        "必填:自然养护h(>=0)",
        "选填:吊装h",
        "必填:体积m3(>0)",
        "必填:重量kg(>0)",
        "必填:前置item_id分号分隔",
        "选填:留空按CPM自动反推",
        "说明列(以#开头的注释行会被自动忽略)",
    ]
    pred_strs: Dict[int, List[str]] = {i: [] for i in range(len(mini.items))}
    for u, v in mini.edges:
        pred_strs[v].append(str(u))

    comp_data_rows = [
        [
            it.item_id,
            it.spec_name,
            it.is_special,
            it.mold_type,
            it.proc_time,
            it.cure_time,
            it.hoist_time,
            it.volume,
            it.weight,
            ";".join(pred_strs[it.item_id]),
            "" if it.item_id >= 4 else it.due_date,
            "示例构件(末2件演示留空due_date自动CPM反推)",
        ]
        for it in mini.items
    ]

    proj_headers = ["key", "value", "comment"]
    proj_rows = [
        ["# 参数键名", "参数值", "必填/选填说明(选填留空继承base_26默认值)"],
        ["scenario_name", "template_demo_6", "必填: 算例唯一名称"],
        ["t_deadline", 216.0, "必填: 合同总工期(小时h), 派生 max_time=1.8*t_deadline"],
        ["num_beds", 2, "必填: 工厂物理生产台位数量 M (>=1)"],
        ["mold_inventory", "1;1;2", "必填: 各物理模具组库存套数(分号分隔或JSON列表, 每项>=1)"],
        ["mold_group_map", "0;0;1;2", "选填: 各mold_type对应的物理模具组索引(留空默认1:1)"],
        ["num_trucks", 4, "选填: 运输车队总车辆数 V_total (留空默认10)"],
        ["truck_max_weight", 30000.0, "选填: 单车最大载重kg (留空默认30000.0)"],
        ["truck_max_vol", 20.0, "选填: 单车最大装载体积m3 (留空默认20.0)"],
        ["nominal_transit_time", 0.0, "选填: 标准单程在途时长h (留空默认0.0)"],
        ["initial_site_cap", 2, "选填: 初始工地堆场容量上限(件, 留空默认4)"],
        ["site_cap_schedule", "120.0:1", "选填: 时变堆场缩容表 '时刻h:新容量;...' 或JSON列表"],
        ["ext_load_windows", "", "选填: 外部负荷不可用窗口 '起h-止h@台位ID;...' 或JSON列表"],
        ["packing_mode", "knapsack", "选填: knapsack(通用载重体积装箱) 或 discrete_rules(仅26块基准)"],
    ]

    rate_headers = ["rate_name", "value", "comment"]
    rate_rows = [
        ["# 费率名称", "金额(元或元/h)", "整表选填: 留空或删除行自动继承 base_26 基准费率"],
        ["c_setup", C_SETUP, "换模人工与耗材费(元/次)"],
        ["c_trip", C_TRIP, "单车固定发运台班运费(元/车次)"],
        ["c_hold", C_HOLD, "工厂成品库仓储占用费(元/件/h)"],
        ["c_site_occ", C_SITE_OCC, "施工现场堆场占用费(元/件/h)"],
        ["c_demurrage", C_DEMURRAGE, "现场超时压车滞期费(元/辆/h, 超60min免赔期后计提)"],
        ["c_crane_idle", C_CRANE_IDLE, "现场塔吊窝工台班费(元/h, 首车到场激活后计提)"],
        ["c_late", round(C_LATE, 4), "总工期超期线性违约费率(元/h)"],
        ["c_late_cap", C_LATE_CAP, "总工期超期违约金封顶上限(元)"],
        ["total_prod_cost_ref", TOTAL_PROD_COST_REF, "项目总生产参考成本(元, 用于计算未完工边际罚金)"],
    ]

    try:
        import openpyxl  # type: ignore

        wb = openpyxl.Workbook()
        ws_comp = wb.active
        ws_comp.title = "components"
        ws_comp.append(comp_headers)
        ws_comp.append(comp_comment_row)
        for r in comp_data_rows:
            ws_comp.append(r)

        ws_proj = wb.create_sheet("project_config")
        ws_proj.append(proj_headers)
        for r in proj_rows:
            ws_proj.append(r)

        ws_rate = wb.create_sheet("cost_rates")
        ws_rate.append(rate_headers)
        for r in rate_rows:
            ws_rate.append(r)

        wb.save(target)
        return target
    except ImportError:
        csv_dir = target.parent / f"{target.stem}_csv"
        csv_dir.mkdir(parents=True, exist_ok=True)
        for fname, headers, body in (
            ("components.csv", comp_headers, [comp_comment_row] + comp_data_rows),
            ("project_config.csv", proj_headers, proj_rows),
            ("cost_rates.csv", rate_headers, rate_rows),
        ):
            with (csv_dir / fname).open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                writer.writerows(body)
        print(
            f"[ScenarioGenerator] 当前环境未安装 openpyxl，已自动优雅降级导出同结构 CSV 模板目录 -> {csv_dir}"
        )
        return csv_dir


def init_default_scenarios(out_dir: Optional[Union[str, Path]] = None) -> Dict[str, Path]:
    """一键生成 base_26.json、mini_6.json、scale_60.json 与标准空白导入模板。"""
    base_dir = Path(out_dir) if out_dir is not None else DEFAULT_SCENARIOS_DIR
    base_dir.mkdir(parents=True, exist_ok=True)

    sc_26 = build_default_26_item_scenario().model_copy(update={"name": "base_26"})
    validate_scenario_hard(sc_26)
    p_26 = save_scenario_json(sc_26, base_dir / "base_26.json")

    sc_6 = generate_mini_6_scenario(name="mini_6")
    p_6 = save_scenario_json(sc_6, base_dir / "mini_6.json")

    sc_60 = generate_parametric_scenario(target_n_items=60, name="scale_60", seed=42)
    p_60 = save_scenario_json(sc_60, base_dir / f"{sc_60.name}.json")

    p_tpl = export_blank_template(base_dir / "scenario_template.xlsx")
    return {
        "base_26": p_26,
        "mini_6": p_6,
        "scale_60": p_60,
        "template": p_tpl,
    }


def _print_summary(scenario: ScenarioConfig, out_path: Path) -> None:
    """打印算例硬校验通过摘要及动态派生边界。"""
    stats = validate_scenario_hard(scenario)
    print(
        f"[ScenarioGenerator] 算例已生成并通过硬校验 -> {out_path}\n"
        f"  name={scenario.name} | N={stats['n_items']} | edges={len(scenario.edges)} | "
        f"m_beds={scenario.m_beds} | v_total={scenario.v_total} | packing={scenario.packing_mode}\n"
        f"  t_deadline={scenario.t_deadline:.1f}h | derived max_time={stats['max_time']:.1f}h | "
        f"derived max_steps={stats['max_steps']}"
    )


def main() -> None:
    """CLI 双模式入口：支持表格导入、参数化生成、模板导出与默认算例一键初始化。"""
    parser = argparse.ArgumentParser(
        description="OMW 双模式算例导入与装配式建筑参数化生成器"
    )
    parser.add_argument(
        "--import_excel",
        "--import-excel",
        dest="import_excel",
        type=str,
        default="",
        help="待导入的 3-Sheet Excel (.xlsx) 文件路径或同结构 CSV 目录路径。",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="启用参数化工程算例生成模式。",
    )
    parser.add_argument(
        "--n_items",
        "--n-items",
        dest="n_items",
        type=int,
        default=60,
        help="目标构件规模（允许按整标准层结构个位数自然浮动）。",
    )
    parser.add_argument(
        "--exact_n",
        "--exact-n",
        dest="exact_n",
        action="store_true",
        help="强制裁剪或屋面补齐至精确的 --n_items 件数。",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="",
        help="输出算例名称（缺省自动按实际规模命名为 scale_{N}）。",
    )
    parser.add_argument("--seed", type=int, default=42, help="参数化生成随机种子。")
    parser.add_argument(
        "--deadline_tightness",
        "--deadline-tightness",
        dest="deadline_tightness",
        type=float,
        default=1.0,
        help="工期松紧调节系数（默认 1.0；>1 更紧，<1 更宽松）。",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="输出 JSON 文件路径（缺省写入 configs/scenarios/{name}.json）。",
    )
    parser.add_argument(
        "--export_template",
        "--export-template",
        dest="export_template",
        type=str,
        default="",
        help="导出空白标准导入模板 .xlsx（若无 openpyxl 自动降级 CSV 目录）。",
    )
    parser.add_argument(
        "--init_defaults",
        "--init-defaults",
        dest="init_defaults",
        action="store_true",
        help="一键初始化 base_26.json、mini_6.json、scale_60.json 与导入模板。",
    )
    args = parser.parse_args()

    executed = False
    if args.init_defaults:
        paths = init_default_scenarios()
        for k, p in paths.items():
            print(f"[ScenarioGenerator] Initialized {k}: {p}")
        executed = True

    if args.export_template:
        tpl_out = export_blank_template(args.export_template)
        print(f"[ScenarioGenerator] Template exported -> {tpl_out}")
        executed = True

    if args.import_excel:
        sc = import_scenario_from_tables(args.import_excel)
        out_p = (
            Path(args.out)
            if args.out
            else (DEFAULT_SCENARIOS_DIR / f"{sc.name}.json")
        )
        save_scenario_json(sc, out_p)
        _print_summary(sc, out_p)
        executed = True

    if args.generate:
        sc = generate_parametric_scenario(
            target_n_items=args.n_items,
            name=args.name or None,
            seed=args.seed,
            deadline_tightness=args.deadline_tightness,
            exact_n=args.exact_n,
        )
        out_p = (
            Path(args.out)
            if args.out
            else (DEFAULT_SCENARIOS_DIR / f"{sc.name}.json")
        )
        save_scenario_json(sc, out_p)
        _print_summary(sc, out_p)
        executed = True

    if not executed:
        parser.error(
            "请至少指定一种运行模式：--import_excel、--generate、--export_template 或 --init_defaults"
        )


if __name__ == "__main__":
    main()
