"""Global environment, physical, economic, and normalization configuration for OMW."""

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional, Tuple


# =============================================================================
# Paths & Compute Device
# =============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_DIR: Path = PROJECT_ROOT / "results"
CHECKPOINT_DIR: Path = RESULTS_DIR / "checkpoints"
LOG_DIR: Path = RESULTS_DIR / "logs"

DEVICE: str = os.getenv("OMW_DEVICE", "cuda:0")


@dataclass(frozen=True)
class RunPaths:
    """Isolated per-run directory layout under results/{algo_name}_{YYYYMMDD_HHMMSS}/."""

    run_dir: Path
    checkpoints_dir: Path
    logs_dir: Path
    figures_dir: Path
    run_timestamp: str


def ensure_dirs() -> None:
    """Create result, checkpoint, and log directories if they do not exist."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def create_run_dir(
    algo_name: str = "mappo",
    run_timestamp: Optional[str] = None,
    results_dir: Optional[Path] = None,
) -> RunPaths:
    """Create a timestamped run directory with checkpoints/, logs/, and figures/ subdirs."""
    ts = run_timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    run_dir = base_dir / f"{algo_name}_{ts}"
    checkpoints_dir = run_dir / "checkpoints"
    logs_dir = run_dir / "logs"
    figures_dir = run_dir / "figures"

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    return RunPaths(
        run_dir=run_dir,
        checkpoints_dir=checkpoints_dir,
        logs_dir=logs_dir,
        figures_dir=figures_dir,
        run_timestamp=ts,
    )


def _to_json_safe(obj: Any) -> Any:
    """Convert dataclasses, Pydantic models, Paths, and tuples into JSON-safe objects."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _resolve_git_commit() -> str:
    """获取当前工作区 git 短提交号（不可用时优雅返回 unknown）。"""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8", errors="ignore").strip() or "unknown"
    except Exception:
        return "unknown"


def save_config_snapshot(
    run_paths: RunPaths,
    algo_name: str,
    scenario_name: str,
    seed: int,
    start_time: str,
    train_cfg: Any,
    env_cfg: Any,
    scenario: Any = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save algorithm, scenario, hyperparameters, seed, git_commit, and start time to config_snapshot.json."""
    snapshot: Dict[str, Any] = {
        "algo_name": algo_name,
        "scenario_name": scenario_name,
        "seed": int(seed),
        "start_time": start_time,
        "git_commit": _resolve_git_commit(),
        "run_timestamp": run_paths.run_timestamp,
        "run_dir": str(run_paths.run_dir),
        "train_cfg": _to_json_safe(train_cfg),
        "env_cfg": _to_json_safe(env_cfg),
    }
    if scenario is not None:
        snapshot["scenario"] = _to_json_safe(scenario)
    if extra:
        snapshot.update(extra)

    target = run_paths.run_dir / "config_snapshot.json"
    with target.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False, default=str)
    return target


# =============================================================================
# Core Physical & Engine Switches
# =============================================================================
M_BEDS: int = 2
V_TOTAL: int = 10
K_WINDOW: int = 5
T_TRANSIT: float = 0.0
C_SITE_MAX_DEFAULT: int = 4

CURE_ON_BED: bool = False
CRANE_START_MODE: str = "from_first_arrival"
CRANE_BILLING_MODE: str = "s_curve"  # 主线默认 "s_curve" | "legacy"（仅作回归兼容）
QC_FAIL_PROB: float = 0.0

ENABLE_MASK_ANNEALING: bool = True
SOFT_MASK_ANNEAL_END: float = 0.20
ENABLE_INVARIANTS: bool = True
ENABLE_TRACE: bool = False


# =============================================================================
# Time & Operation Durations (Unit: hours)
# =============================================================================
SETUP_TIME: float = 1.0
CURE_TIME_DEFAULT: float = 72.0
T_UNLOAD: float = 10.0 / 60.0
T_HOIST_SPECIAL: float = 45.0 / 60.0
T_HOIST_NORMAL: float = 26.0 / 60.0
T_FREE_WAIT: float = 1.0

T_DEADLINE: float = 42.0 * 24.0
MAX_TIME_MULTIPLIER: float = 1.8
MAX_TIME: float = T_DEADLINE * MAX_TIME_MULTIPLIER
MAX_STEPS_MIN: int = 2000
MAX_STEPS_PER_ITEM: int = 10


# =============================================================================
# Economic Cost Rates (Unit: CNY / CNY per hour)
# =============================================================================
C_SETUP: float = 500.0
C_TRIP: float = 1500.0
C_HOLD: float = 3.6
C_SITE_OCC: float = 6.0
C_DEMURRAGE: float = 360.0
C_CRANE_IDLE: float = 2800.0
C_STARVE: float = 350.0
STARVE_BUF_H: float = 4.0
SCALE_REF_COST: bool = True  # 多规模默认在环境侧缩放参考成本（勿与 use_scale_grad_norm 叠加）
ENABLE_SLOT_DAG_EXT: bool = False  # 可选 7 维 DAG 槽位观测扩展（默认关闭）

TOTAL_PROD_COST_REF: float = 500000.0
C_LATE_CAP: float = 250000.0
C_LATE: float = C_LATE_CAP / 240.0
FAIL_MARGIN_RATIO: float = 0.15


# =============================================================================
# Observation Normalization Constants (Spec v3.1 Section 7.1)
# =============================================================================
C_INV_REF: float = 15.0
C_SITE_MAX_REF: float = 4.0
H_LOOKAHEAD: float = 72.0
T_CYCLE_REF: float = 100.0
T_WAIT_REF: float = 24.0
S_REF: float = 168.0


# =============================================================================
# Reward Shaping & Termination Constants (Spec v5.0 Section 7)
# =============================================================================
REFERENCE_CORE_COST: float = 10000.0
GAMMA: float = 0.99
POTENTIAL_WEIGHTS: Tuple[float, ...] = (0.00, 0.15, 0.35, 0.45, 0.55, 0.55, 1.00)

ALPHA_INIT: float = 0.2
ALPHA_ANNEAL_START: float = 0.40
ALPHA_ANNEAL_END: float = 0.80


# =============================================================================
# Heuristic Scoring Coefficients
# =============================================================================
URGENCY_W1: float = 0.5
URGENCY_W2: float = 0.5
ADMISSION_BETA: float = 24.0
ADMISSION_GAMMA: float = 24.0


@dataclass
class EnvConfig:
    """Structured configuration for the OMW discrete-event RL environment."""

    device: str = DEVICE
    m_beds: int = M_BEDS
    v_total: int = V_TOTAL
    k_window: int = K_WINDOW
    t_transit: float = T_TRANSIT
    c_site_max: int = C_SITE_MAX_DEFAULT

    cure_on_bed: bool = CURE_ON_BED
    crane_start_mode: str = CRANE_START_MODE
    crane_billing_mode: str = CRANE_BILLING_MODE
    qc_fail_prob: float = QC_FAIL_PROB

    enable_mask_annealing: bool = ENABLE_MASK_ANNEALING
    soft_mask_anneal_end: float = SOFT_MASK_ANNEAL_END
    enable_invariants: bool = ENABLE_INVARIANTS
    enable_trace: bool = ENABLE_TRACE

    setup_time: float = SETUP_TIME
    t_unload: float = T_UNLOAD
    t_free_wait: float = T_FREE_WAIT
    t_deadline: float = T_DEADLINE
    max_time_multiplier: float = MAX_TIME_MULTIPLIER
    max_steps_min: int = MAX_STEPS_MIN
    max_steps_per_item: int = MAX_STEPS_PER_ITEM

    c_setup: float = C_SETUP
    c_trip: float = C_TRIP
    c_hold: float = C_HOLD
    c_site_occ: float = C_SITE_OCC
    c_demurrage: float = C_DEMURRAGE
    c_crane_idle: float = C_CRANE_IDLE
    c_starve: float = C_STARVE
    starve_buf_h: float = STARVE_BUF_H
    scale_ref_cost: bool = SCALE_REF_COST
    enable_slot_dag_ext: bool = ENABLE_SLOT_DAG_EXT
    c_late: float = C_LATE
    c_late_cap: float = C_LATE_CAP
    total_prod_cost_ref: float = TOTAL_PROD_COST_REF
    fail_margin_ratio: float = FAIL_MARGIN_RATIO

    c_inv_ref: float = C_INV_REF
    c_site_max_ref: float = C_SITE_MAX_REF
    h_lookahead: float = H_LOOKAHEAD
    t_cycle_ref: float = T_CYCLE_REF
    t_wait_ref: float = T_WAIT_REF
    s_ref: float = S_REF

    reference_core_cost: float = REFERENCE_CORE_COST
    gamma: float = GAMMA
    potential_weights: Tuple[float, ...] = field(default_factory=lambda: POTENTIAL_WEIGHTS)
    alpha_init: float = ALPHA_INIT
    alpha_anneal_start: float = ALPHA_ANNEAL_START
    alpha_anneal_end: float = ALPHA_ANNEAL_END

    urgency_w1: float = URGENCY_W1
    urgency_w2: float = URGENCY_W2
    admission_beta: float = ADMISSION_BETA
    admission_gamma: float = ADMISSION_GAMMA

    @property
    def max_time(self) -> float:
        """Maximum simulation horizon in hours before forced failure termination."""
        return self.t_deadline * self.max_time_multiplier

    def max_steps(self, num_items: int) -> int:
        """Compute effective decision step truncation limit for N items."""
        return max(self.max_steps_min, self.max_steps_per_item * num_items)
