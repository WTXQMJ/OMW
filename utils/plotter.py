"""Algorithm-agnostic, data-driven publication figure generator for OMW.

Strictly decoupled from env/, algo/, models/, and agents/.
All figures are single-canvas plots (no multi-panel subplots; only
scale_runtime_dual_axis.png uses ax.twinx()) and follow the no-title rule.
Actor Loss is dynamically split into one independent PNG per agent.
"""

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.plot_config import (
    PlotConfig,
    apply_plot_style,
    merge_plot_config,
    save_figure,
    style_axes,
)


COST_SERIES_SPECS: List[Tuple[str, str, str]] = [
    ("setup", "Mold Setup", "#2B5B84"),
    ("trip", "Transport Trip", "#4E84C4"),
    ("hold", "Factory Holding", "#7FB3D5"),
    ("site_occ", "Site Occupancy", "#E69F00"),
    ("demurrage", "Truck Demurrage", "#D55E00"),
    ("crane_idle", "Crane Idle", "#CC79A7"),
    ("deadline", "Deadline Penalty", "#999999"),
]

SUMMARY_COST_SPECS: List[Tuple[str, str, str]] = [
    ("cost_setup_mean", "Mold Setup", "#2B5B84"),
    ("cost_trip_mean", "Transport Trip", "#4E84C4"),
    ("cost_hold_mean", "Factory Holding", "#7FB3D5"),
    ("cost_site_occ_mean", "Site Occupancy", "#E69F00"),
    ("cost_demurrage_mean", "Truck Demurrage", "#D55E00"),
    ("cost_crane_idle_mean", "Crane Idle", "#CC79A7"),
    ("cost_deadline_mean", "Deadline Penalty", "#999999"),
]

ALGO_PALETTE: List[str] = [
    "#2B5B84",
    "#D55E00",
    "#2CA02C",
    "#E69F00",
    "#9467BD",
    "#8C564B",
    "#17BECF",
]


def _resolve_cfg(style: Optional[Union[PlotConfig, Dict[str, Any]]] = None) -> PlotConfig:
    if isinstance(style, PlotConfig):
        return style
    style_dict = apply_plot_style(style_overrides=style)
    return merge_plot_config(None, style_dict)


def _read_csv_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    if not path.exists() or path.stat().st_size == 0:
        return [], []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = [dict(r) for r in reader]
        return fieldnames, rows
    except Exception as exc:
        print(f"[SKIP] Failed to read CSV {path}: {exc}")
        return [], []


def _read_json_dict(path: Path) -> Dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        print(f"[SKIP] Failed to parse JSON {path}: {exc}")
        return {}


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val in ("", None):
        return default
    try:
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _extract_numeric_series(
    rows: List[Dict[str, str]],
    x_col: str,
    y_col: str,
) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[float] = []
    ys: List[float] = []
    for r in rows:
        xv = r.get(x_col, "")
        yv = r.get(y_col, "")
        if xv in ("", None) or yv in ("", None):
            continue
        try:
            xf = float(xv)
            yf = float(yv)
        except (TypeError, ValueError):
            continue
        if np.isfinite(xf) and np.isfinite(yf):
            xs.append(xf)
            ys.append(yf)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _resolve_x_col(fieldnames: List[str]) -> str:
    if "update_iter" in fieldnames:
        return "update_iter"
    if "total_episodes" in fieldnames:
        return "total_episodes"
    return ""


def _infer_algo_label(run_path: Path) -> str:
    snap = _read_json_dict(run_path / "config_snapshot.json")
    if snap.get("algo_name"):
        return str(snap["algo_name"])
    name = run_path.name
    return name.split("_")[0] if "_" in name else name


def _find_progress_x(rows: List[Dict[str, str]], x_col: str, target_p: float) -> Optional[float]:
    if not rows or "progress" not in rows[0]:
        return None
    for r in rows:
        p = _safe_float(r.get("progress"), float("nan"))
        x = _safe_float(r.get(x_col), float("nan"))
        if np.isfinite(p) and np.isfinite(x) and p >= target_p:
            return x
    return None


def _annotate_schedule_milestones(
    ax: Any,
    rows: List[Dict[str, str]],
    x_col: str,
    cfg: PlotConfig,
) -> None:
    x_soft = _find_progress_x(rows, x_col, 0.20)
    x_pbrs_s = _find_progress_x(rows, x_col, 0.40)
    x_pbrs_e = _find_progress_x(rows, x_col, 0.80)
    if x_soft is not None:
        ax.axvline(x_soft, color="#7F7F7F", linestyle=":", linewidth=cfg.ref_lw, label="Soft Mask Off (20%)")
    if x_pbrs_s is not None and x_pbrs_e is not None and x_pbrs_e > x_pbrs_s:
        ax.axvspan(x_pbrs_s, x_pbrs_e, color="#BCBD22", alpha=0.10, label="PBRS Anneal (40%-80%)")


# =============================================================================
# Category 1: Training Convergence & Diagnostics
# =============================================================================
def plot_convergence_return(
    run_dirs: Sequence[Union[str, Path]],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Plot single-run or multi-algorithm Mean +/- Std normalized episode return."""
    cfg = _resolve_cfg(style)
    grouped: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    used_x_col = "update_iter"
    first_rows: List[Dict[str, str]] = []

    for rd in run_dirs:
        rd_path = Path(rd)
        csv_path = rd_path / "logs" / "train_metrics.csv"
        if not csv_path.exists():
            continue
        fields, rows = _read_csv_rows(csv_path)
        x_col = _resolve_x_col(fields)
        if not x_col or "mean_ep_return" not in fields:
            continue
        used_x_col = x_col
        if not first_rows:
            first_rows = rows
        xs, ys = _extract_numeric_series(rows, x_col, "mean_ep_return")
        if xs.size > 0:
            algo = _infer_algo_label(rd_path)
            grouped.setdefault(algo, []).append((xs, ys))

    if not grouped:
        print("[SKIP] convergence_return.png: missing train_metrics.csv or mean_ep_return column.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)

    for idx, (algo, series_list) in enumerate(sorted(grouped.items())):
        color = ALGO_PALETTE[idx % len(ALGO_PALETTE)]
        if len(series_list) == 1:
            xs, ys = series_list[0]
            ax.plot(xs, ys, color=color, linewidth=cfg.main_lw, label=algo)
        else:
            common_x = np.unique(np.concatenate([s[0] for s in series_list]))
            interp_ys = np.vstack([np.interp(common_x, s[0], s[1]) for s in series_list])
            mean_y = np.mean(interp_ys, axis=0)
            std_y = np.std(interp_ys, axis=0)
            ax.plot(common_x, mean_y, color=color, linewidth=cfg.main_lw, label=f"{algo} (n={len(series_list)})")
            ax.fill_between(common_x, mean_y - std_y, mean_y + std_y, color=color, alpha=0.18)

    if first_rows:
        _annotate_schedule_milestones(ax, first_rows, used_x_col, cfg)

    ax.set_xlabel("Update Iteration" if used_x_col == "update_iter" else "Total Episodes", labelpad=cfg.labelpad)
    ax.set_ylabel("Normalized Episode Return (-)", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_convergence_tpc(
    run_dirs: Sequence[Union[str, Path]],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
    heuristic_tpc: Optional[float] = None,
) -> Optional[Path]:
    """Plot single-run or multi-algorithm evaluation true TPC convergence curve."""
    cfg = _resolve_cfg(style)
    grouped: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    used_x_col = "update_iter"
    first_rows: List[Dict[str, str]] = []

    for rd in run_dirs:
        rd_path = Path(rd)
        csv_path = rd_path / "logs" / "train_metrics.csv"
        if not csv_path.exists():
            continue
        fields, rows = _read_csv_rows(csv_path)
        x_col = _resolve_x_col(fields)
        if not x_col or "eval_tpc" not in fields:
            continue
        used_x_col = x_col
        if not first_rows:
            first_rows = rows
        xs, ys = _extract_numeric_series(rows, x_col, "eval_tpc")
        if xs.size > 0:
            algo = _infer_algo_label(rd_path)
            grouped.setdefault(algo, []).append((xs, ys))

    if not grouped:
        print("[SKIP] convergence_tpc.png: missing train_metrics.csv or eval_tpc data.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)

    for idx, (algo, series_list) in enumerate(sorted(grouped.items())):
        color = ALGO_PALETTE[idx % len(ALGO_PALETTE)]
        if len(series_list) == 1:
            xs, ys = series_list[0]
            ax.plot(xs, ys, color=color, linewidth=cfg.main_lw, marker="o", markersize=3.5, label=f"{algo} Eval TPC")
            ax.plot(xs, np.minimum.accumulate(ys), color=color, linewidth=cfg.ref_lw, linestyle="--", alpha=0.8, label=f"{algo} Best-So-Far")
        else:
            common_x = np.unique(np.concatenate([s[0] for s in series_list]))
            interp_ys = np.vstack([np.interp(common_x, s[0], s[1]) for s in series_list])
            mean_y = np.mean(interp_ys, axis=0)
            std_y = np.std(interp_ys, axis=0)
            ax.plot(common_x, mean_y, color=color, linewidth=cfg.main_lw, label=f"{algo} (n={len(series_list)})")
            ax.fill_between(common_x, mean_y - std_y, mean_y + std_y, color=color, alpha=0.18)

    if heuristic_tpc is not None and np.isfinite(heuristic_tpc):
        ax.axhline(heuristic_tpc, color="#333333", linestyle="-.", linewidth=cfg.ref_lw, label="Heuristic Baseline")
    if first_rows:
        _annotate_schedule_milestones(ax, first_rows, used_x_col, cfg)

    ax.set_xlabel("Update Iteration" if used_x_col == "update_iter" else "Total Episodes", labelpad=cfg.labelpad)
    ax.set_ylabel("Total Project Cost (CNY)", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_actor_losses(
    metrics_csv: Union[str, Path],
    out_dir: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> List[Path]:
    """Dynamically scan *_actor_loss columns and output one standalone PNG per agent."""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(metrics_csv))
    x_col = _resolve_x_col(fields)
    actor_cols = [c for c in fields if c.endswith("_actor_loss")]

    if not rows or not x_col or not actor_cols:
        print("[SKIP] actor_loss_{agent}.png: missing train_metrics.csv or *_actor_loss columns.")
        return []

    saved: List[Path] = []
    target_dir = Path(out_dir)
    for idx, col_name in enumerate(actor_cols):
        agent_key = col_name[: -len("_actor_loss")].strip("_").lower() or f"agent{idx}"
        xs, ys = _extract_numeric_series(rows, x_col, col_name)
        if xs.size == 0:
            print(f"[SKIP] actor_loss_{agent_key}.png: no valid numeric points.")
            continue

        fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
        style_axes(ax, cfg)
        color = ALGO_PALETTE[idx % len(ALGO_PALETTE)]
        ax.plot(xs, ys, color=color, linewidth=cfg.main_lw, label=f"{agent_key.upper()} Actor Loss")
        ax.set_xlabel("Update Iteration" if x_col == "update_iter" else "Total Episodes", labelpad=cfg.labelpad)
        ax.set_ylabel(f"{agent_key.upper()} Actor Policy Loss (-)", labelpad=cfg.labelpad)
        ax.legend(frameon=False, loc="best")
        saved.append(save_figure(fig, target_dir / f"actor_loss_{agent_key}.png", dpi=cfg.dpi))

    return saved


def plot_critic_value_loss(
    metrics_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Plot centralized critic value loss curve from train_metrics.csv."""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(metrics_csv))
    x_col = _resolve_x_col(fields)
    y_col = "critic_loss" if "critic_loss" in fields else ("value_loss" if "value_loss" in fields else "")
    if not rows or not x_col or not y_col:
        print("[SKIP] critic_value_loss.png: missing train_metrics.csv or critic_loss column.")
        return None

    xs, ys = _extract_numeric_series(rows, x_col, y_col)
    if xs.size == 0:
        print("[SKIP] critic_value_loss.png: no valid numeric points.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)
    ax.plot(xs, ys, color="#D55E00", linewidth=cfg.main_lw, label="Critic Value Loss")
    ax.set_xlabel("Update Iteration" if x_col == "update_iter" else "Total Episodes", labelpad=cfg.labelpad)
    ax.set_ylabel("Critic Value Loss (-)", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_policy_entropy(
    metrics_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Plot policy entropy curve from train_metrics.csv."""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(metrics_csv))
    x_col = _resolve_x_col(fields)
    if not rows or not x_col or "entropy" not in fields:
        print("[SKIP] policy_entropy.png: missing train_metrics.csv or entropy column.")
        return None

    xs, ys = _extract_numeric_series(rows, x_col, "entropy")
    if xs.size == 0:
        print("[SKIP] policy_entropy.png: no valid numeric points.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)
    ax.plot(xs, ys, color="#9467BD", linewidth=cfg.main_lw, label="Policy Entropy")
    ax.set_xlabel("Update Iteration" if x_col == "update_iter" else "Total Episodes", labelpad=cfg.labelpad)
    ax.set_ylabel("Policy Entropy (nats)", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


# =============================================================================
# Category 2 & 4: Comparison, Ablation & Behavior
# =============================================================================
def plot_cost_breakdown_stacked(
    source_path: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Plot 7-item engineering cost stacked bar chart from benchmark_summary.csv or best_trace.json."""
    cfg = _resolve_cfg(style)
    src = Path(source_path)
    if not src.exists():
        print(f"[SKIP] cost_breakdown_stacked.png: {src} not found.")
        return None

    if src.suffix.lower() == ".json":
        trace_data = _read_json_dict(src)
        bd = trace_data.get("cost_breakdown")
        if not isinstance(bd, dict):
            events = trace_data.get("events")
            if isinstance(events, list) and events:
                bd = events[-1].get("cost_breakdown")
        if not isinstance(bd, dict) or not bd:
            print("[SKIP] cost_breakdown_stacked.png: cost_breakdown missing in best_trace.json.")
            return None

        fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
        style_axes(ax, cfg)
        bottom = 0.0
        for key, label, color in COST_SERIES_SPECS:
            val = _safe_float(bd.get(key, 0.0))
            ax.bar([0], [val], bottom=bottom, width=0.45, color=color, edgecolor="black", linewidth=0.5, label=label)
            bottom += val
        fail_pen = _safe_float(trace_data.get("trunc_fail_penalty", 0.0))
        if fail_pen > 0.0:
            ax.bar([0], [fail_pen], bottom=bottom, width=0.45, color="#444444", edgecolor="black", linewidth=0.5, label="Fail Penalty")
        ax.set_xticks([0])
        ax.set_xticklabels(["Best Solution"])
        ax.set_xlim(-0.8, 0.8)
        ax.set_xlabel("Schedule Solution", labelpad=cfg.labelpad)
        ax.set_ylabel("Cumulative Cost (CNY)", labelpad=cfg.labelpad)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        return save_figure(fig, out_path, dpi=cfg.dpi)

    fields, rows = _read_csv_rows(src)
    if not rows or "algo_name" not in fields:
        print("[SKIP] cost_breakdown_stacked.png: benchmark_summary.csv missing or lacks algo_name.")
        return None
    present_specs = [(c, lbl, col) for c, lbl, col in SUMMARY_COST_SPECS if c in fields]
    if not present_specs:
        print("[SKIP] cost_breakdown_stacked.png: cost mean columns missing.")
        return None

    labels = [
        f"{r.get('algo_name', '')}\n({r.get('scenario_name', '')})" if r.get("scenario_name") else r.get("algo_name", "")
        for r in rows
    ]
    x = np.arange(len(labels))
    bottoms = np.zeros(len(labels), dtype=np.float64)

    fig, ax = plt.subplots(figsize=cfg.figsize_wide, constrained_layout=True)
    style_axes(ax, cfg)
    for col_name, disp_label, color in present_specs:
        vals = np.array([_safe_float(r.get(col_name, 0.0)) for r in rows], dtype=np.float64)
        ax.bar(x, vals, bottom=bottoms, width=0.5, color=color, edgecolor="black", linewidth=0.5, label=disp_label)
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_xlabel("Algorithm / Scenario", labelpad=cfg.labelpad)
    ax.set_ylabel("Mean Cost Breakdown (CNY)", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_multi_seed_boxplot(
    raw_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Plot multi-seed TPC distribution boxplot from benchmark_raw.csv."""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(raw_csv))
    if not rows or "algo_name" not in fields or "tpc" not in fields:
        print("[SKIP] multi_seed_boxplot.png: benchmark_raw.csv missing or lacks algo_name/tpc.")
        return None

    grouped: Dict[str, List[float]] = {}
    for r in rows:
        algo = r.get("algo_name", "").strip()
        val_str = r.get("tpc", "")
        if not algo or val_str in ("", None):
            continue
        try:
            val = float(val_str)
        except ValueError:
            continue
        if np.isfinite(val):
            grouped.setdefault(algo, []).append(val)

    if not grouped:
        print("[SKIP] multi_seed_boxplot.png: no valid numeric TPC records.")
        return None

    labels = sorted(grouped.keys())
    data = [grouped[k] for k in labels]

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.45)
    for idx, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(ALGO_PALETTE[idx % len(ALGO_PALETTE)])
        patch.set_alpha(0.75)
        patch.set_linewidth(cfg.axes_linewidth)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(cfg.ref_lw)

    ax.tick_params(axis="x", labelrotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")
    ax.set_xlabel("Algorithm", labelpad=cfg.labelpad)
    ax.set_ylabel("Total Project Cost (CNY)", labelpad=cfg.labelpad)
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_cost_makespan_pareto(
    summary_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
    t_deadline: float = 1008.0,
) -> Optional[Path]:
    """Plot Cost vs Makespan Pareto scatter with error bars and T_deadline line."""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(summary_csv))
    required = {"algo_name", "tpc_mean", "makespan_mean"}
    if not rows or not required.issubset(set(fields)):
        print("[SKIP] cost_makespan_pareto.png: benchmark_summary.csv missing required columns.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)

    plotted = 0
    for idx, r in enumerate(rows):
        algo = r.get("algo_name", "")
        scen = r.get("scenario_name", "")
        label = f"{algo} ({scen})" if scen else algo
        ms = _safe_float(r.get("makespan_mean"), float("nan"))
        tpc = _safe_float(r.get("tpc_mean"), float("nan"))
        if not (np.isfinite(ms) and np.isfinite(tpc)):
            continue
        ms_std = _safe_float(r.get("makespan_std", 0.0))
        tpc_std = _safe_float(r.get("tpc_std", 0.0))
        color = ALGO_PALETTE[idx % len(ALGO_PALETTE)]
        ax.errorbar(
            ms,
            tpc,
            xerr=ms_std,
            yerr=tpc_std,
            fmt="o",
            markersize=7,
            capsize=4,
            color=color,
            linewidth=cfg.ref_lw,
            label=label,
        )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("[SKIP] cost_makespan_pareto.png: no valid Pareto points.")
        return None

    ax.axvline(
        t_deadline,
        color="#D62728",
        linestyle="--",
        linewidth=cfg.ref_lw,
        label=f"Deadline ({t_deadline:.0f} h)",
    )
    ax.set_xlabel("Makespan (h)", labelpad=cfg.labelpad)
    ax.set_ylabel("Total Project Cost (CNY)", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_ablation_comparison(
    summary_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
    ablation_algos: Optional[Sequence[str]] = None,
) -> Optional[Path]:
    """Plot ablation variant comparison bar chart from benchmark_summary.csv."""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(summary_csv))
    if not rows or "algo_name" not in fields or "tpc_mean" not in fields:
        print("[SKIP] ablation_comparison.png: benchmark_summary.csv missing or lacks required columns.")
        return None

    ablation_keywords = (
        "ablation",
        "wo_",
        "no_popart",
        "no_mask",
        "no_pbrs",
        "shared_onehot",
        "mlp",
        "alpha_",
        "mode_a",
    )
    if ablation_algos:
        allowed = set(ablation_algos)
        ab_rows = [r for r in rows if r.get("algo_name", "") in allowed]
    else:
        ab_rows = [
            r for r in rows
            if any(kw in r.get("algo_name", "").lower() for kw in ablation_keywords)
        ]
        # 若存在消融变体且同算例存在对应完整基线（如 mappo / happo），自动纳入首条作基准参照
        if ab_rows:
            existing_names = {r.get("algo_name", "") for r in ab_rows}
            base_candidates = {
                r.get("algo_name", "").split("_wo_")[0].split("_mode_a")[0]
                for r in ab_rows
            }
            for r in rows:
                name = r.get("algo_name", "")
                pert = (r.get("perturbation_name") or "det").strip() or "det"
                if name in base_candidates and name not in existing_names and pert == "det":
                    ab_rows.insert(0, r)
                    existing_names.add(name)

    if len(ab_rows) < 2:
        print("[SKIP] ablation_comparison.png: fewer than 2 ablation variants present in benchmark_summary.csv.")
        return None

    labels = [r.get("algo_name", "") for r in ab_rows]
    means = [_safe_float(r.get("tpc_mean", 0.0)) for r in ab_rows]
    stds = [_safe_float(r.get("tpc_std", 0.0)) for r in ab_rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)
    colors = [ALGO_PALETTE[i % len(ALGO_PALETTE)] for i in range(len(labels))]
    ax.bar(x, means, yerr=stds, capsize=4, width=0.5, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    # 纵轴从最小值附近起始，避免 TPC 量级相近时柱高差异被压平
    lo = min(m - s for m, s in zip(means, stds))
    hi = max(m + s for m, s in zip(means, stds))
    pad = max((hi - lo) * 0.15, 1.0)
    ax.set_ylim(max(0.0, lo - pad), hi + pad)
    ax.set_xlabel("Ablation Configuration", labelpad=cfg.labelpad)
    ax.set_ylabel("Total Project Cost (CNY)", labelpad=cfg.labelpad)
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_action_distribution(
    source_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Plot PA / TA / AA wait/hold/idle ratios from train_metrics.csv or benchmark_summary.csv."""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(source_csv))
    if not rows:
        print(f"[SKIP] action_distribution.png: {source_csv} missing or empty.")
        return None

    x_col = _resolve_x_col(fields)
    if x_col and any(c in fields for c in ("pa_wait_ratio", "ta_hold_ratio", "aa_idle_ratio")):
        specs = [
            ("pa_wait_ratio", "PA Wait Ratio", "#2B5B84"),
            ("ta_hold_ratio", "TA Hold Ratio", "#E69F00"),
            ("aa_idle_ratio", "AA Idle Ratio", "#2CA02C"),
        ]
        fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
        style_axes(ax, cfg)
        plotted = 0
        for col_name, label, color in specs:
            if col_name in fields:
                xs, ys = _extract_numeric_series(rows, x_col, col_name)
                if xs.size > 0:
                    ax.plot(xs, ys * 100.0, color=color, linewidth=cfg.main_lw, label=label)
                    plotted += 1
        if plotted == 0:
            plt.close(fig)
            print("[SKIP] action_distribution.png: no valid ratio data.")
            return None
        ax.set_xlabel("Update Iteration" if x_col == "update_iter" else "Total Episodes", labelpad=cfg.labelpad)
        ax.set_ylabel("Wait / Hold / Idle Ratio (%)", labelpad=cfg.labelpad)
        ax.set_ylim(bottom=0.0)
        ax.legend(frameon=False, loc="best")
        return save_figure(fig, out_path, dpi=cfg.dpi)

    summary_cols = ("pa_wait_ratio_mean", "ta_hold_ratio_mean", "aa_idle_ratio_mean")
    if "algo_name" in fields and any(c in fields for c in summary_cols):
        labels = [r.get("algo_name", "") for r in rows]
        x = np.arange(len(labels))
        width = 0.25
        fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
        style_axes(ax, cfg)
        offsets = [
            (-width, "pa_wait_ratio_mean", "PA Wait", "#2B5B84"),
            (0.0, "ta_hold_ratio_mean", "TA Hold", "#E69F00"),
            (width, "aa_idle_ratio_mean", "AA Idle", "#2CA02C"),
        ]
        for dx, col, disp, color in offsets:
            if col in fields:
                vals = [100.0 * _safe_float(r.get(col, 0.0)) for r in rows]
                ax.bar(x + dx, vals, width=width, color=color, edgecolor="black", linewidth=0.5, label=disp)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Algorithm", labelpad=cfg.labelpad)
        ax.set_ylabel("Wait / Hold / Idle Ratio (%)", labelpad=cfg.labelpad)
        ax.legend(frameon=False, loc="best")
        return save_figure(fig, out_path, dpi=cfg.dpi)

    print("[SKIP] action_distribution.png: required ratio columns missing.")
    return None


# =============================================================================
# Category 3 & 5: Physical Mechanism & Generalization / Disturbance
# =============================================================================
def plot_pta_synchronized_gantt(
    trace_json: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Plot standalone 3-stage synchronized Gantt (PA beds/setup/72h cure, TA trips, AA crane/idle)."""
    cfg = _resolve_cfg(style)
    trace_data = _read_json_dict(Path(trace_json))
    events = trace_data.get("events")
    if not isinstance(events, list) or not events:
        print("[SKIP] pta_synchronized_gantt.png: events missing in best_trace.json.")
        return None

    bed_prod: Dict[int, List[Tuple[float, float]]] = {}
    bed_setup_pts: Dict[int, List[float]] = {}
    cure_spans: List[Tuple[float, float]] = []
    ta_trips: List[Tuple[float, float]] = []
    crane_work: List[Tuple[float, float]] = []
    crane_idle: List[Tuple[float, float]] = []

    active_beds: Dict[int, Tuple[float, int]] = {}
    prev_bed_mold: Dict[int, int] = {}
    uncured_start: Dict[int, float] = {}
    active_crane_start: Optional[float] = None
    crane_activated = False
    idle_start: Optional[float] = None

    for ev in events:
        t_now = _safe_float(ev.get("t_now", 0.0))

        bed_state = ev.get("bed_state")
        bed_item = ev.get("bed_item")
        bed_mold = ev.get("bed_mold")
        if isinstance(bed_state, list) and isinstance(bed_item, list):
            for b_idx, b_st in enumerate(bed_state):
                bed_prod.setdefault(b_idx, [])
                bed_setup_pts.setdefault(b_idx, [])
                item_id = int(bed_item[b_idx]) if b_idx < len(bed_item) else -1
                if int(b_st) == 1 and item_id >= 0:
                    if b_idx not in active_beds:
                        active_beds[b_idx] = (t_now, item_id)
                        if isinstance(bed_mold, list) and b_idx < len(bed_mold):
                            m_val = int(bed_mold[b_idx])
                            if b_idx in prev_bed_mold and prev_bed_mold[b_idx] != m_val:
                                bed_setup_pts[b_idx].append(t_now)
                            prev_bed_mold[b_idx] = m_val
                else:
                    if b_idx in active_beds:
                        t_start, _ = active_beds.pop(b_idx)
                        if t_now > t_start:
                            bed_prod[b_idx].append((t_start, t_now - t_start))

        item_status = ev.get("item_status")
        item_cured = ev.get("item_is_cured")
        if isinstance(item_status, list) and isinstance(item_cured, list):
            for i_idx, (st_val, cured_val) in enumerate(zip(item_status, item_cured)):
                if int(st_val) == 2 and not bool(cured_val):
                    if i_idx not in uncured_start:
                        uncured_start[i_idx] = t_now
                elif i_idx in uncured_start and (bool(cured_val) or int(st_val) > 2):
                    c_start = uncured_start.pop(i_idx)
                    if t_now > c_start:
                        cure_spans.append((c_start, t_now - c_start))

        if ev.get("active_agent") == "TA" and ev.get("action") not in (None, 0):
            ta_trips.append((t_now, 0.8))

        crane_busy = ev.get("crane_busy")
        if crane_busy is not None:
            if bool(crane_busy):
                crane_activated = True
                if idle_start is not None:
                    if t_now > idle_start:
                        crane_idle.append((idle_start, t_now - idle_start))
                    idle_start = None
                if active_crane_start is None:
                    active_crane_start = t_now
            else:
                if active_crane_start is not None:
                    if t_now > active_crane_start:
                        crane_work.append((active_crane_start, t_now - active_crane_start))
                    active_crane_start = None
                if crane_activated and idle_start is None:
                    idle_start = t_now

    lanes: List[Tuple[str, List[Tuple[float, float]], str]] = []
    for b_idx in sorted(bed_prod.keys()):
        if bed_prod[b_idx]:
            lanes.append((f"PA Bed {b_idx}", bed_prod[b_idx], "#2B5B84"))
    if cure_spans:
        lanes.append(("PA 72h Curing", cure_spans, "#7FB3D5"))
    if ta_trips:
        lanes.append(("TA Dispatch", ta_trips, "#E69F00"))
    if crane_work:
        lanes.append(("AA Crane Hoist", crane_work, "#2CA02C"))
    if crane_idle:
        lanes.append(("AA Crane Idle", crane_idle, "#CC79A7"))

    if not lanes:
        print("[SKIP] pta_synchronized_gantt.png: no Gantt intervals reconstructed.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize_wide, constrained_layout=True)
    style_axes(ax, cfg)
    y_ticks: List[int] = []
    y_labels: List[str] = []
    for idx, (label, spans, color) in enumerate(lanes):
        ax.broken_barh(spans, (idx - 0.35, 0.7), facecolors=color, edgecolors="black", linewidth=0.35, alpha=0.88)
        y_ticks.append(idx)
        y_labels.append(label)
        if label.startswith("PA Bed "):
            b_idx = int(label.split()[-1])
            pts = bed_setup_pts.get(b_idx, [])
            if pts:
                ax.scatter(pts, [idx] * len(pts), marker="D", color="#D55E00", s=24, zorder=5)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Simulation Time (h)", labelpad=cfg.labelpad)
    ax.set_ylabel("Supply Chain Stage", labelpad=cfg.labelpad)
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_physical_state_trajectory(
    trace_json: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """Plot factory inventory, site buffer (with C_site_max red line), and site trucks over time."""
    cfg = _resolve_cfg(style)
    trace_data = _read_json_dict(Path(trace_json))
    events = trace_data.get("events")
    if not isinstance(events, list) or not events:
        print("[SKIP] physical_state_trajectory.png: events missing in best_trace.json.")
        return None

    ts: List[float] = []
    factory_total: List[float] = []
    site_buf: List[float] = []
    site_cap: List[float] = []
    trucks_site: List[float] = []

    for ev in events:
        sc = ev.get("status_counts")
        if "t_now" not in ev or not isinstance(sc, list) or len(sc) < 6:
            continue
        ts.append(_safe_float(ev.get("t_now")))
        factory_total.append(_safe_float(sc[2]))
        site_buf.append(_safe_float(sc[5]))
        site_cap.append(_safe_float(ev.get("site_cap", 0)))
        tc = ev.get("truck_counts", [0, 0, 0])
        trucks_site.append(_safe_float(tc[1] if isinstance(tc, list) and len(tc) > 1 else 0))

    if not ts:
        print("[SKIP] physical_state_trajectory.png: no valid trajectory points.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize_wide, constrained_layout=True)
    style_axes(ax, cfg)
    ax.step(ts, factory_total, where="post", color="#2B5B84", linewidth=cfg.main_lw, label="Factory Inventory (Items)")
    ax.step(ts, site_buf, where="post", color="#E69F00", linewidth=cfg.main_lw, label="Site Buffer Occupancy (Items)")
    ax.step(ts, trucks_site, where="post", color="#9467BD", linewidth=cfg.ref_lw, label="Trucks at Site (Count)")
    ax.step(ts, site_cap, where="post", color="#D62728", linewidth=cfg.ref_lw, linestyle="--", label=r"Site Capacity Limit ($C_{\mathrm{site,max}}$)")

    ax.set_xlabel("Simulation Time (h)", labelpad=cfg.labelpad)
    ax.set_ylabel("Inventory / Buffer / Truck Count (-)", labelpad=cfg.labelpad)
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


def _parse_scale_size(scenario_name: str) -> Optional[int]:
    m = re.search(r"(\d+)", scenario_name)
    return int(m.group(1)) if m else None


def plot_scale_runtime_dual_axis(
    summary_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
    perturbation_filter: Optional[str] = "det",
) -> Optional[Path]:
    """第 12 号图：按算法分曲线绘制跨规模（26/~30/~60/~120/~180）TPC（左轴）与单局求解耗时（右轴 twinx）。"""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(summary_csv))
    required = {"scenario_name", "tpc_mean", "inference_time_s_mean"}
    if not rows or not required.issubset(set(fields)):
        print("[SKIP] scale_runtime_dual_axis.png: benchmark_summary.csv missing required columns.")
        return None

    # 优先过滤指定扰动工况（默认 det），防 det 与 severe 混画；无匹配时自动回退全部行
    if perturbation_filter and "perturbation_name" in fields:
        filtered = [
            r for r in rows
            if ((r.get("perturbation_name") or "det").strip() or "det") == perturbation_filter
        ]
        use_rows = filtered if filtered else rows
    else:
        use_rows = rows

    # 按 algo_name -> {n_items: (tpc_mean, runtime_s)} 分组，动态解析任意 scale_{N} 真实块数
    algo_series: Dict[str, Dict[int, List[Tuple[float, float]]]] = {}
    all_scales: set[int] = set()
    for r in use_rows:
        n_items = _parse_scale_size(r.get("scenario_name", ""))
        if n_items is None:
            continue
        algo = (r.get("algo_name") or "algo").strip() or "algo"
        tpc = _safe_float(r.get("tpc_mean"), float("nan"))
        rt = _safe_float(r.get("inference_time_s_mean"), float("nan"))
        if np.isfinite(tpc) and np.isfinite(rt):
            algo_series.setdefault(algo, {}).setdefault(n_items, []).append((tpc, rt))
            all_scales.add(n_items)

    # 仅保留覆盖 >= 2 个规模的算法曲线
    valid_algos = {
        algo: sc_map for algo, sc_map in algo_series.items() if len(sc_map) >= 2
    }
    if len(all_scales) < 2 or not valid_algos:
        print("[SKIP] scale_runtime_dual_axis.png: fewer than 2 problem scales available.")
        return None

    # 若存在 best_rule，计算各算法跨规模平均相对成本降幅用于图例标注
    best_rule_tpc: Dict[int, float] = {}
    if "best_rule" in valid_algos:
        for sc_n, pts in valid_algos["best_rule"].items():
            best_rule_tpc[sc_n] = float(np.mean([p[0] for p in pts]))

    fig, ax1 = plt.subplots(figsize=cfg.figsize_wide, constrained_layout=True)
    style_axes(ax1, cfg)
    ax2 = ax1.twinx()
    style_axes(ax2, cfg, show_right_spine=True)

    all_rts: List[float] = []
    legend_handles = []
    legend_labels: List[str] = []

    for idx, (algo, sc_map) in enumerate(sorted(valid_algos.items())):
        scales = sorted(sc_map.keys())
        tpc_vals = [float(np.mean([p[0] for p in sc_map[s]])) for s in scales]
        rt_vals = [max(1e-6, float(np.mean([p[1] for p in sc_map[s]]))) for s in scales]
        all_rts.extend(rt_vals)
        color = ALGO_PALETTE[idx % len(ALGO_PALETTE)]

        delta_tag = ""
        if algo != "best_rule" and best_rule_tpc:
            rels = [
                (tpc_vals[k] - best_rule_tpc[s]) / max(1.0, best_rule_tpc[s]) * 100.0
                for k, s in enumerate(scales)
                if s in best_rule_tpc
            ]
            if rels:
                delta_tag = f" ({float(np.mean(rels)):+.1f}%)"

        h1 = ax1.plot(
            scales,
            tpc_vals,
            color=color,
            linewidth=cfg.main_lw,
            marker="o",
            label=f"{algo} TPC{delta_tag}",
        )
        h2 = ax2.plot(
            scales,
            rt_vals,
            color=color,
            linewidth=cfg.ref_lw,
            linestyle="--",
            marker="s",
            alpha=0.80,
            label=f"{algo} Runtime",
        )
        legend_handles.extend(h1 + h2)
        legend_labels.extend([h.get_label() for h in (h1 + h2)])

    # 若不同算法求解耗时跨度超 50 倍（如毫秒级 MARL vs 百秒级元启发式），右轴自动切换对数坐标
    if all_rts and (max(all_rts) / max(1e-6, min(all_rts))) > 50.0:
        ax2.set_yscale("log")

    ax1.set_xlabel("Problem Scale (Items)", labelpad=cfg.labelpad)
    ax1.set_ylabel("Total Project Cost (CNY)", labelpad=cfg.labelpad)
    ax2.set_ylabel("Single-Episode Runtime (s)", labelpad=cfg.labelpad)
    ax1.set_xticks(sorted(all_scales))
    ax1.legend(
        legend_handles,
        legend_labels,
        frameon=False,
        loc="best",
        ncol=2 if len(valid_algos) > 2 else 1,
    )
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_disturbance_tail_risk(
    raw_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
    mc_raw_csv: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """绘制随机扰动下 TPC 经验 CDF 与 CVaR95 对比图（优先读 benchmark_mc_raw.csv 真实单局明细）。"""
    cfg = _resolve_cfg(style)
    grouped: Dict[str, List[float]] = {}

    # 优先读取 CRN 蒙特卡洛单局级明细表 benchmark_mc_raw.csv（真实 5x50=250 局分布）
    mc_path = Path(mc_raw_csv) if mc_raw_csv is not None else (Path(raw_csv).parent / "benchmark_mc_raw.csv")
    if mc_path.exists() and mc_path.stat().st_size > 0:
        mc_fields, mc_rows = _read_csv_rows(mc_path)
        if mc_rows and "algo_name" in mc_fields and "tpc" in mc_fields:
            for r in mc_rows:
                pert = (r.get("perturbation_name") or "").strip().lower()
                if pert == "det":
                    continue
                algo = r.get("algo_name", "").strip()
                val = _safe_float(r.get("tpc"), float("nan"))
                if algo and np.isfinite(val):
                    grouped.setdefault(algo, []).append(val)

    # 若无 benchmark_mc_raw.csv，回退扫描 benchmark_raw.csv 中的非 det 扰动记录
    if not grouped:
        fields, rows = _read_csv_rows(Path(raw_csv))
        if not rows or "algo_name" not in fields or "tpc" not in fields:
            print("[SKIP] disturbance_tail_risk.png: no MC or disturbance records found.")
            return None

        disturb_kws = ("disturb", "qc", "noise", "delay", "stochastic", "transit", "mc_")
        for r in rows:
            pert = (r.get("perturbation_name") or "").strip().lower()
            scen = r.get("scenario_name", "").lower()
            mode = r.get("eval_mode", "").lower()
            is_stoch = (pert != "" and pert != "det") or any(
                k in scen for k in disturb_kws
            ) or any(k in mode for k in disturb_kws)
            if not is_stoch:
                continue
            algo = r.get("algo_name", "").strip()
            val = _safe_float(r.get("tpc"), float("nan"))
            if algo and np.isfinite(val):
                grouped.setdefault(algo, []).append(val)

    if not grouped:
        print("[SKIP] disturbance_tail_risk.png: no disturbance scenario records found.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)
    for idx, (algo, vals) in enumerate(sorted(grouped.items())):
        arr = np.sort(np.asarray(vals, dtype=np.float64))
        cdf = np.arange(1, len(arr) + 1, dtype=np.float64) / float(len(arr))
        color = ALGO_PALETTE[idx % len(ALGO_PALETTE)]
        q95_idx = max(0, int(np.ceil(0.95 * len(arr))) - 1)
        cvar95 = float(np.mean(arr[q95_idx:]))
        ax.step(arr, cdf, where="post", color=color, linewidth=cfg.main_lw, label=f"{algo} (CVaR95={cvar95:.0f})")

    ax.axhline(0.95, color="#D62728", linestyle="--", linewidth=cfg.ref_lw, label="95th Percentile")
    ax.set_xlabel("Total Project Cost (CNY)", labelpad=cfg.labelpad)
    ax.set_ylabel("Cumulative Probability (-)", labelpad=cfg.labelpad)
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


# =============================================================================
# Dual Entrypoints & CLI
# =============================================================================
def plot_run_figures(
    run_dir: Union[str, Path],
    style_overrides: Optional[Dict[str, Any]] = None,
) -> List[Path]:
    """Generate single-run standalone figures from {run_dir}/logs/ into {run_dir}/figures/."""
    cfg = _resolve_cfg(style_overrides)
    run_path = Path(run_dir)
    logs_dir = run_path / "logs"
    figures_dir = run_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    metrics_csv = logs_dir / "train_metrics.csv"
    if metrics_csv.exists():
        for res in (
            plot_convergence_return([run_path], figures_dir / "convergence_return.png", cfg),
            plot_convergence_tpc([run_path], figures_dir / "convergence_tpc.png", cfg),
            plot_critic_value_loss(metrics_csv, figures_dir / "critic_value_loss.png", cfg),
            plot_policy_entropy(metrics_csv, figures_dir / "policy_entropy.png", cfg),
            plot_action_distribution(metrics_csv, figures_dir / "action_distribution.png", cfg),
        ):
            if res is not None:
                saved.append(res)
        saved.extend(plot_actor_losses(metrics_csv, figures_dir, cfg))
    else:
        print(f"[SKIP] {metrics_csv} not found; skipping training curve figures.")

    trace_json = logs_dir / "best_trace.json"
    if trace_json.exists():
        for res in (
            plot_cost_breakdown_stacked(trace_json, figures_dir / "cost_breakdown_stacked.png", cfg),
            plot_pta_synchronized_gantt(trace_json, figures_dir / "pta_synchronized_gantt.png", cfg),
            plot_physical_state_trajectory(trace_json, figures_dir / "physical_state_trajectory.png", cfg),
        ):
            if res is not None:
                saved.append(res)
    else:
        print(f"[SKIP] {trace_json} not found; skipping trace figures.")

    return saved


def _write_filtered_csv(
    src: Path,
    out_dir: Path,
    scenario_filter: Optional[str],
    perturbation_filter: Optional[str],
) -> Path:
    """按 scenario_name / perturbation_name 过滤 CSV 并写出副本，返回副本路径。"""
    dst = out_dir / src.name
    fields, rows = _read_csv_rows(src)
    if not fields:
        return dst
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    for r in rows:
        scen = (r.get("scenario_name") or "").strip()
        pert = (r.get("perturbation_name") or "det").strip() or "det"
        if scenario_filter and scen != scenario_filter:
            continue
        if perturbation_filter and pert != perturbation_filter:
            continue
        kept.append(r)
    with dst.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    print(f"[Filter] {src.name}: {len(rows)} -> {len(kept)} rows (scenario={scenario_filter}, pert={perturbation_filter})")
    return dst


def plot_paired_difference(
    mc_raw_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
    ref_algo: str = "best_rule",
) -> Optional[Path]:
    """绘制同扰动样本（CRN mc_seed）配对差值分布图（TPC_algo - TPC_ref，负值表示优于基准）。"""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(mc_raw_csv))
    if not rows or not {"algo_name", "mc_seed", "tpc"}.issubset(set(fields)):
        print("[SKIP] paired_difference.png: benchmark_mc_raw.csv missing required columns.")
        return None

    by_algo: Dict[str, Dict[str, List[float]]] = {}
    for r in rows:
        algo = (r.get("algo_name") or "").strip()
        mc_s = str(r.get("mc_seed") or "").strip()
        val = _safe_float(r.get("tpc"), float("nan"))
        if algo and mc_s and np.isfinite(val):
            by_algo.setdefault(algo, {}).setdefault(mc_s, []).append(val)

    if ref_algo not in by_algo:
        print(f"[SKIP] paired_difference.png: reference algo '{ref_algo}' not found.")
        return None
    ref_map = {k: float(np.mean(v)) for k, v in by_algo[ref_algo].items()}

    labels, diffs = [], []
    for algo in sorted(by_algo.keys()):
        if algo == ref_algo:
            continue
        cur_map = {k: float(np.mean(v)) for k, v in by_algo[algo].items()}
        common = sorted(set(cur_map.keys()) & set(ref_map.keys()))
        if len(common) < 2:
            continue
        labels.append(algo)
        diffs.append([cur_map[s] - ref_map[s] for s in common])

    if not diffs:
        print("[SKIP] paired_difference.png: no paired CRN samples available.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)
    bp = ax.boxplot(diffs, tick_labels=labels, patch_artist=True, widths=0.45)
    for idx, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(ALGO_PALETTE[idx % len(ALGO_PALETTE)])
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(cfg.ref_lw)
    ax.axhline(0.0, color="#D62728", linestyle="--", linewidth=cfg.ref_lw, label=f"Ref ({ref_algo})")
    ax.tick_params(axis="x", labelrotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")
    ax.set_xlabel("Algorithm", labelpad=cfg.labelpad)
    ax.set_ylabel(f"Paired TPC Diff vs {ref_algo} (CNY)", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_runtime_cost_pareto(
    summary_csv: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """绘制在线决策耗时（对数 X 轴，ms）与总成本 TPC（Y 轴）帕累托对比图。"""
    cfg = _resolve_cfg(style)
    fields, rows = _read_csv_rows(Path(summary_csv))
    if not rows or not {"algo_name", "tpc_mean", "inference_time_s_mean"}.issubset(set(fields)):
        print("[SKIP] runtime_cost_pareto.png: benchmark_summary.csv missing required columns.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)
    plotted = 0
    for idx, r in enumerate(rows):
        t_ms = _safe_float(r.get("inference_time_s_mean"), float("nan")) * 1000.0
        tpc = _safe_float(r.get("tpc_mean"), float("nan"))
        tpc_std = _safe_float(r.get("tpc_std", 0.0))
        if not (np.isfinite(t_ms) and t_ms > 0.0 and np.isfinite(tpc)):
            continue
        algo = r.get("algo_name", "")
        color = ALGO_PALETTE[idx % len(ALGO_PALETTE)]
        ax.errorbar(
            t_ms,
            tpc,
            yerr=tpc_std,
            fmt="s",
            markersize=7,
            capsize=4,
            color=color,
            linewidth=cfg.ref_lw,
            label=algo,
        )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("[SKIP] runtime_cost_pareto.png: no valid runtime/TPC points.")
        return None

    ax.set_xscale("log")
    ax.set_xlabel("Online Decision / Episode Time (ms, log scale)", labelpad=cfg.labelpad)
    ax.set_ylabel("Total Project Cost (CNY)", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_rolling_window_bookings(
    plan_json: Union[str, Path],
    out_path: Union[str, Path],
    style: Optional[Union[PlotConfig, Dict[str, Any]]] = None,
) -> Optional[Path]:
    """绘制 RollingTimeWindowPlanner 输出的塔吊 PC 专项班组 P50/P90 预约时间窗甘特图。"""
    cfg = _resolve_cfg(style)
    data = _read_json_dict(Path(plan_json))
    bookings = data.get("crane_booking_windows")
    if not isinstance(bookings, list) or not bookings:
        print("[SKIP] rolling_window_bookings.png: crane_booking_windows missing.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize_wide, constrained_layout=True)
    style_axes(ax, cfg)
    y_pos = np.arange(len(bookings))
    for idx, w in enumerate(bookings):
        s90, e90 = _safe_float(w.get("p90_start_h")), _safe_float(w.get("p90_end_h"))
        s50, e50 = _safe_float(w.get("p50_start_h")), _safe_float(w.get("p50_end_h"))
        ax.barh(
            idx,
            max(e90 - s90, 0.5),
            left=s90,
            height=0.55,
            color="#AEC7E8",
            edgecolor="#1F77B4",
            linewidth=0.8,
            label="P90 Risk-Buffered Window" if idx == 0 else None,
        )
        ax.barh(
            idx,
            max(e50 - s50, 0.5),
            left=s50,
            height=0.30,
            color="#1F77B4",
            label="P50 Expected Window" if idx == 0 else None,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"Window {i + 1} ({w.get('n_items', 0)} pcs)" for i, w in enumerate(bookings)])
    ax.invert_yaxis()
    ax.set_xlabel("Project Time (h)", labelpad=cfg.labelpad)
    ax.set_ylabel("PC Crane Booking Slot", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="best")
    return save_figure(fig, out_path, dpi=cfg.dpi)


def plot_benchmark_comparison(
    results_dir: Union[str, Path] = "results",
    out_dir: Union[str, Path] = "results/comparison_figures",
    run_dirs: Optional[Sequence[Union[str, Path]]] = None,
    style_overrides: Optional[Dict[str, Any]] = None,
    t_deadline: float = 1008.0,
    ablation_algos: Optional[Sequence[str]] = None,
    scenario_filter: Optional[str] = None,
    perturbation_filter: Optional[str] = None,
) -> List[Path]:
    """Generate cross-algorithm comparison figures from benchmark CSVs and optional run_dirs."""
    cfg = _resolve_cfg(style_overrides)
    res_path = Path(results_dir)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    summary_csv = res_path / "benchmark_summary.csv"
    raw_csv = res_path / "benchmark_raw.csv"
    mc_raw_csv = res_path / "benchmark_mc_raw.csv"

    # 按算例/扰动过滤：写入 out_dir/_filtered/ 临时副本，原始 CSV 只读不改
    if scenario_filter or perturbation_filter:
        filt_dir = target_dir / "_filtered"
        summary_csv = _write_filtered_csv(summary_csv, filt_dir, scenario_filter, perturbation_filter)
        raw_csv = _write_filtered_csv(raw_csv, filt_dir, scenario_filter, perturbation_filter)
        if not perturbation_filter or perturbation_filter != "det":
            mc_raw_csv = _write_filtered_csv(mc_raw_csv, filt_dir, scenario_filter, perturbation_filter)

    for res in (
        plot_cost_breakdown_stacked(summary_csv, target_dir / "cost_breakdown_stacked.png", cfg),
        plot_multi_seed_boxplot(raw_csv, target_dir / "multi_seed_boxplot.png", cfg),
        plot_cost_makespan_pareto(summary_csv, target_dir / "cost_makespan_pareto.png", cfg, t_deadline=t_deadline),
        plot_ablation_comparison(summary_csv, target_dir / "ablation_comparison.png", cfg, ablation_algos=ablation_algos),
        plot_action_distribution(summary_csv, target_dir / "action_distribution.png", cfg),
        plot_scale_runtime_dual_axis(summary_csv, target_dir / "scale_runtime_dual_axis.png", cfg),
        plot_disturbance_tail_risk(raw_csv, target_dir / "disturbance_tail_risk.png", cfg, mc_raw_csv=mc_raw_csv),
        plot_paired_difference(mc_raw_csv, target_dir / "paired_difference.png", cfg),
        plot_runtime_cost_pareto(summary_csv, target_dir / "runtime_cost_pareto.png", cfg),
    ):
        if res is not None:
            saved.append(res)

    if run_dirs:
        for res in (
            plot_convergence_return(run_dirs, target_dir / "convergence_return.png", cfg),
            plot_convergence_tpc(run_dirs, target_dir / "convergence_tpc.png", cfg),
        ):
            if res is not None:
                saved.append(res)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate standalone publication-grade OMW figures.")
    parser.add_argument("--run_dir", "--run-dir", dest="run_dir", type=str, default="", help="Single run directory under results/.")
    parser.add_argument("--compare", action="store_true", help="Generate cross-algorithm benchmark comparison figures.")
    parser.add_argument("--results_dir", "--results-dir", dest="results_dir", type=str, default="results", help="Root results directory.")
    parser.add_argument("--out_dir", "--out-dir", dest="out_dir", type=str, default="results/comparison_figures", help="Output dir for comparison figures.")
    parser.add_argument("--run_dirs", "--run-dirs", dest="run_dirs", nargs="*", default=None, help="Optional run dirs for multi-algorithm convergence.")
    parser.add_argument("--dpi", type=int, default=600, help="Export DPI (600-1200).")
    parser.add_argument("--t_deadline", "--t-deadline", dest="t_deadline", type=float, default=1008.0, help="Deadline reference line in hours.")
    parser.add_argument("--scenario", type=str, default=None, help="仅绘制指定 scenario_name（如 base_26）。")
    parser.add_argument("--perturbation", type=str, default=None, help="仅绘制指定 perturbation_name（如 det / full_stochastic_severe）。")
    parser.add_argument("--plan-json", "--plan_json", dest="plan_json", type=str, default="", help="滚动时间窗规划器输出 JSON 路径（绘制 P50/P90 预约窗图）。")
    args = parser.parse_args()

    overrides: Dict[str, Any] = {"dpi": args.dpi}
    if args.plan_json:
        out_p = Path(args.out_dir) / "rolling_window_bookings.png"
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        res = plot_rolling_window_bookings(args.plan_json, out_p, style=overrides)
        if res is not None:
            print(f"[Plotter] Generated rolling window figure -> {res}")
    if args.run_dir:
        outs = plot_run_figures(args.run_dir, style_overrides=overrides)
        print(f"[Plotter] Generated {len(outs)} run figure(s) in {Path(args.run_dir) / 'figures'}")
    if args.compare or args.run_dirs:
        outs = plot_benchmark_comparison(
            results_dir=args.results_dir,
            out_dir=args.out_dir,
            run_dirs=args.run_dirs,
            style_overrides=overrides,
            t_deadline=args.t_deadline,
            scenario_filter=args.scenario,
            perturbation_filter=args.perturbation,
        )
        print(f"[Plotter] Generated {len(outs)} comparison figure(s) in {args.out_dir}")


if __name__ == "__main__":
    main()
