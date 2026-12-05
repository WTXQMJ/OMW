"""Algorithm-agnostic, data-driven publication figure generator for OMW."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.plot_config import PlotConfig, apply_plot_style, style_axes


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


def _read_csv_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    if not path.exists() or path.stat().st_size == 0:
        return [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    return fieldnames, rows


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


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val in ("", None):
        return default
    try:
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _save_fig(fig: plt.Figure, out_path: Path, cfg: PlotConfig) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=cfg.dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_convergence_dual(
    rows: List[Dict[str, str]],
    fieldnames: List[str],
    out_path: Path,
    cfg: PlotConfig,
) -> Optional[Path]:
    x_col = "update_iter" if "update_iter" in fieldnames else (
        "total_episodes" if "total_episodes" in fieldnames else ""
    )
    if not x_col:
        print("[Plotter] Warning: missing x-axis column (update_iter/total_episodes); skipping convergence plot.")
        return None

    has_ret = "mean_ep_return" in fieldnames
    has_tpc = "eval_tpc" in fieldnames
    if not has_ret and not has_tpc:
        print("[Plotter] Warning: missing mean_ep_return and eval_tpc; skipping convergence plot.")
        return None

    x_ret, y_ret = _extract_numeric_series(rows, x_col, "mean_ep_return") if has_ret else (np.array([]), np.array([]))
    x_tpc, y_tpc = _extract_numeric_series(rows, x_col, "eval_tpc") if has_tpc else (np.array([]), np.array([]))
    if x_ret.size == 0 and x_tpc.size == 0:
        print("[Plotter] Warning: no valid numeric points for convergence plot; skipping.")
        return None

    fig, axes = plt.subplots(1, 2, figsize=cfg.figsize_wide, constrained_layout=True)
    x_label = "Update Iteration" if x_col == "update_iter" else "Total Episodes"

    ax_l, ax_r = axes[0], axes[1]
    style_axes(ax_l, cfg)
    style_axes(ax_r, cfg)

    if x_ret.size > 0:
        ax_l.plot(x_ret, y_ret, color="#1f77b4", linewidth=cfg.main_lw, label="Mean Episode Return")
        ax_l.legend(frameon=False, loc="best")
    ax_l.set_xlabel(x_label, labelpad=cfg.labelpad)
    ax_l.set_ylabel("Episode Return (-)", labelpad=cfg.labelpad)

    if x_tpc.size > 0:
        ax_r.plot(x_tpc, y_tpc, color="#d62728", linewidth=cfg.main_lw, marker="o", markersize=3.5, label="Eval True TPC")
        best_running = np.minimum.accumulate(y_tpc)
        ax_r.plot(x_tpc, best_running, color="#2ca02c", linewidth=cfg.ref_lw, linestyle="--", label="Best-So-Far TPC")
        ax_r.legend(frameon=False, loc="best")
    ax_r.set_xlabel(x_label, labelpad=cfg.labelpad)
    ax_r.set_ylabel("Total Project Cost (CNY)", labelpad=cfg.labelpad)

    return _save_fig(fig, out_path, cfg)


def _plot_agent_action_ratios(
    rows: List[Dict[str, str]],
    fieldnames: List[str],
    out_path: Path,
    cfg: PlotConfig,
) -> Optional[Path]:
    x_col = "update_iter" if "update_iter" in fieldnames else (
        "total_episodes" if "total_episodes" in fieldnames else ""
    )
    ratio_cols = [
        ("pa_wait_ratio", "PA Wait Ratio", "#1f77b4"),
        ("ta_hold_ratio", "TA Hold Ratio", "#ff7f0e"),
        ("aa_idle_ratio", "AA Idle Ratio", "#2ca02c"),
    ]
    available = [(c, lbl, col) for c, lbl, col in ratio_cols if c in fieldnames]
    if not x_col or not available:
        print("[Plotter] Warning: missing action ratio columns in train_metrics.csv; skipping action ratio plot.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax, cfg)
    plotted = 0
    for col_name, label, color in available:
        xs, ys = _extract_numeric_series(rows, x_col, col_name)
        if xs.size > 0:
            ax.plot(xs, ys * 100.0, linewidth=cfg.main_lw, color=color, label=label)
            plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    ax.set_xlabel("Update Iteration" if x_col == "update_iter" else "Total Episodes", labelpad=cfg.labelpad)
    ax.set_ylabel("Wait / Hold / Idle Ratio (%)", labelpad=cfg.labelpad)
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False, loc="best")
    return _save_fig(fig, out_path, cfg)


def _plot_trace_cost_breakdown(
    trace_data: Dict[str, Any],
    out_path: Path,
    cfg: PlotConfig,
) -> Optional[Path]:
    bd = trace_data.get("cost_breakdown")
    if not isinstance(bd, dict):
        events = trace_data.get("events")
        if isinstance(events, list) and events:
            bd = events[-1].get("cost_breakdown")
    if not isinstance(bd, dict) or not bd:
        print("[Plotter] Warning: cost_breakdown missing in best_trace.json; skipping cost breakdown plot.")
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
        bottom += fail_pen

    ax.set_xticks([0])
    ax.set_xticklabels(["Best Solution"])
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylabel("Cumulative Cost (CNY)", labelpad=cfg.labelpad)
    ax.set_xlabel("Cost Decomposition", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return _save_fig(fig, out_path, cfg)


def _extract_gantt_intervals(events: List[Dict[str, Any]]) -> Dict[str, List[Tuple[float, float, str]]]:
    """Reconstruct PA bed, TA trip, and AA crane intervals from trace events."""
    intervals: Dict[str, List[Tuple[float, float, str]]] = {}
    active_beds: Dict[int, Tuple[float, int]] = {}
    active_crane: Optional[Tuple[float, int, int]] = None

    for ev in events:
        t_now = _safe_float(ev.get("t_now", 0.0))
        bed_item = ev.get("bed_item")
        bed_state = ev.get("bed_state")
        if isinstance(bed_item, list) and isinstance(bed_state, list):
            for b_idx, b_st in enumerate(bed_state):
                row_key = f"PA Bed {b_idx}"
                intervals.setdefault(row_key, [])
                item_id = int(bed_item[b_idx]) if b_idx < len(bed_item) else -1
                if int(b_st) == 1 and item_id >= 0:
                    if b_idx not in active_beds:
                        active_beds[b_idx] = (t_now, item_id)
                else:
                    if b_idx in active_beds:
                        t_start, old_item = active_beds.pop(b_idx)
                        if t_now > t_start:
                            intervals[row_key].append((t_start, t_now, f"Item {old_item}"))

        crane_busy = ev.get("crane_busy")
        crane_item = ev.get("crane_target_item", -1)
        crane_task = ev.get("crane_task_type", 0)
        if crane_busy is not None:
            intervals.setdefault("AA Crane", [])
            if bool(crane_busy):
                if active_crane is None:
                    active_crane = (t_now, int(crane_item), int(crane_task))
            else:
                if active_crane is not None:
                    t_start, old_item, _ = active_crane
                    active_crane = None
                    if t_now > t_start:
                        intervals["AA Crane"].append((t_start, t_now, f"Item {old_item}"))

        if ev.get("active_agent") == "TA" and ev.get("action") not in (None, 0):
            intervals.setdefault("TA Dispatch", []).append((t_now, t_now + 0.5, f"Act {ev.get('action')}"))

    return intervals


def _plot_gantt(
    trace_data: Dict[str, Any],
    out_path: Path,
    cfg: PlotConfig,
) -> Optional[Path]:
    events = trace_data.get("events")
    if not isinstance(events, list) or not events:
        print("[Plotter] Warning: events missing in best_trace.json; skipping Gantt chart.")
        return None

    intervals = _extract_gantt_intervals(events)
    rows_nonempty = [(k, v) for k, v in intervals.items() if v]
    if not rows_nonempty:
        print("[Plotter] Warning: no Gantt intervals reconstructed from trace events; skipping.")
        return None

    fig, ax = plt.subplots(figsize=cfg.figsize_wide, constrained_layout=True)
    style_axes(ax, cfg)

    palette = {"PA": "#2B5B84", "TA": "#E69F00", "AA": "#2CA02C"}
    y_ticks: List[int] = []
    y_labels: List[str] = []
    for idx, (res_name, spans) in enumerate(rows_nonempty):
        prefix = res_name.split()[0]
        color = palette.get(prefix, "#4E84C4")
        broken = [(s, max(0.1, e - s)) for s, e, _ in spans]
        ax.broken_barh(broken, (idx - 0.35, 0.7), facecolors=color, edgecolors="black", linewidth=0.4, alpha=0.88)
        y_ticks.append(idx)
        y_labels.append(res_name)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Simulation Time (h)", labelpad=cfg.labelpad)
    ax.set_ylabel("Supply Chain Resource", labelpad=cfg.labelpad)
    return _save_fig(fig, out_path, cfg)


def _plot_inventory_site_demurrage(
    trace_data: Dict[str, Any],
    out_path: Path,
    cfg: PlotConfig,
) -> Optional[Path]:
    events = trace_data.get("events")
    if not isinstance(events, list) or not events:
        print("[Plotter] Warning: events missing in best_trace.json; skipping inventory/site time-series plot.")
        return None

    ts: List[float] = []
    factory_total: List[float] = []
    factory_cured: List[float] = []
    site_buf: List[float] = []
    site_cap: List[float] = []
    trucks_site: List[float] = []

    for ev in events:
        if "t_now" not in ev or "status_counts" not in ev:
            continue
        sc = ev.get("status_counts", [])
        if not isinstance(sc, list) or len(sc) < 6:
            continue
        ts.append(_safe_float(ev.get("t_now")))
        factory_total.append(_safe_float(sc[2]))
        factory_cured.append(_safe_float(ev.get("is_cured", 0)))
        site_buf.append(_safe_float(sc[5]))
        site_cap.append(_safe_float(ev.get("site_cap", 0)))
        tc = ev.get("truck_counts", [0, 0, 0])
        trucks_site.append(_safe_float(tc[1] if isinstance(tc, list) and len(tc) > 1 else 0))

    if not ts:
        print("[Plotter] Warning: no valid time-series points in best_trace.json; skipping.")
        return None

    fig, axes = plt.subplots(2, 1, figsize=cfg.figsize_tall, sharex=True, constrained_layout=True)
    ax_top, ax_bot = axes[0], axes[1]
    style_axes(ax_top, cfg)
    style_axes(ax_bot, cfg)

    ax_top.step(ts, factory_total, where="post", color="#1f77b4", linewidth=cfg.main_lw, label="Factory Inventory (Total)")
    ax_top.step(ts, factory_cured, where="post", color="#2ca02c", linewidth=cfg.ref_lw, linestyle="--", label="Factory Cured Ready")
    ax_top.set_ylabel("Factory Inventory (Items)", labelpad=cfg.labelpad)
    ax_top.legend(frameon=False, loc="best")

    ax_bot.step(ts, site_buf, where="post", color="#e69f00", linewidth=cfg.main_lw, label="Site Buffer Occupancy")
    ax_bot.step(ts, site_cap, where="post", color="#d62728", linewidth=cfg.ref_lw, linestyle="--", label="Site Capacity Limit")
    ax_bot.step(ts, trucks_site, where="post", color="#9467bd", linewidth=cfg.ref_lw, label="Trucks at Site")
    ax_bot.set_xlabel("Simulation Time (h)", labelpad=cfg.labelpad)
    ax_bot.set_ylabel("Site Buffer & Trucks (Count)", labelpad=cfg.labelpad)
    ax_bot.legend(frameon=False, loc="best")

    return _save_fig(fig, out_path, cfg)


def plot_run_figures(
    run_dir: Union[str, Path],
    style_overrides: Optional[Dict[str, Any]] = None,
) -> List[Path]:
    """Generate single-run publication figures from {run_dir}/logs/ into {run_dir}/figures/."""
    cfg = apply_plot_style(style_overrides=style_overrides)
    run_path = Path(run_dir)
    logs_dir = run_path / "logs"
    figures_dir = run_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    metrics_csv = logs_dir / "train_metrics.csv"
    if metrics_csv.exists():
        fieldnames, rows = _read_csv_rows(metrics_csv)
        if rows:
            p1 = _plot_convergence_dual(rows, fieldnames, figures_dir / "convergence_return_tpc.png", cfg)
            if p1 is not None:
                saved.append(p1)
            p2 = _plot_agent_action_ratios(rows, fieldnames, figures_dir / "agent_action_ratios.png", cfg)
            if p2 is not None:
                saved.append(p2)
    else:
        print(f"[Plotter] Info: {metrics_csv} not found; skipping training convergence figures.")

    trace_json = logs_dir / "best_trace.json"
    if trace_json.exists() and trace_json.stat().st_size > 0:
        try:
            with trace_json.open("r", encoding="utf-8") as f:
                trace_data = json.load(f)
        except Exception as exc:
            print(f"[Plotter] Warning: failed to parse {trace_json}: {exc}")
            trace_data = {}
        if isinstance(trace_data, dict) and trace_data:
            p3 = _plot_trace_cost_breakdown(trace_data, figures_dir / "cost_breakdown_stacked.png", cfg)
            if p3 is not None:
                saved.append(p3)
            p4 = _plot_gantt(trace_data, figures_dir / "schedule_gantt.png", cfg)
            if p4 is not None:
                saved.append(p4)
            p5 = _plot_inventory_site_demurrage(trace_data, figures_dir / "inventory_site_demurrage_ts.png", cfg)
            if p5 is not None:
                saved.append(p5)
    else:
        print(f"[Plotter] Info: {trace_json} not found; skipping trace-based figures.")

    return saved


def _plot_summary_cost_stacked(
    summary_rows: List[Dict[str, str]],
    summary_fields: List[str],
    out_path: Path,
    cfg: PlotConfig,
) -> Optional[Path]:
    if "algo_name" not in summary_fields:
        print("[Plotter] Warning: algo_name missing in benchmark_summary.csv; skipping cost comparison.")
        return None
    present_specs = [(c, lbl, col) for c, lbl, col in SUMMARY_COST_SPECS if c in summary_fields]
    if not present_specs:
        print("[Plotter] Warning: cost mean columns missing in benchmark_summary.csv; skipping cost comparison.")
        return None

    labels = [
        f"{r.get('algo_name', '')}\n({r.get('scenario_name', '')})" if r.get("scenario_name") else r.get("algo_name", "")
        for r in summary_rows
    ]
    x = np.arange(len(labels))
    bottoms = np.zeros(len(labels), dtype=np.float64)

    fig, ax = plt.subplots(figsize=cfg.figsize_wide, constrained_layout=True)
    style_axes(ax, cfg)
    for col_name, disp_label, color in present_specs:
        vals = np.array([_safe_float(r.get(col_name, 0.0)) for r in summary_rows], dtype=np.float64)
        ax.bar(x, vals, bottom=bottoms, width=0.5, color=color, edgecolor="black", linewidth=0.5, label=disp_label)
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Algorithm / Scenario", labelpad=cfg.labelpad)
    ax.set_ylabel("Mean Cost Breakdown (CNY)", labelpad=cfg.labelpad)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return _save_fig(fig, out_path, cfg)


def _plot_summary_tpc_makespan(
    summary_rows: List[Dict[str, str]],
    summary_fields: List[str],
    out_path: Path,
    cfg: PlotConfig,
) -> Optional[Path]:
    if "algo_name" not in summary_fields or "tpc_mean" not in summary_fields:
        print("[Plotter] Warning: required columns missing for TPC/Makespan comparison; skipping.")
        return None

    labels = [r.get("algo_name", "") for r in summary_rows]
    x = np.arange(len(labels))
    tpc_mean = np.array([_safe_float(r.get("tpc_mean", 0.0)) for r in summary_rows])
    tpc_std = np.array([_safe_float(r.get("tpc_std", 0.0)) for r in summary_rows])

    has_ms = "makespan_mean" in summary_fields
    fig, axes = plt.subplots(1, 2 if has_ms else 1, figsize=cfg.figsize_wide if has_ms else cfg.figsize, constrained_layout=True)
    ax_l = axes[0] if has_ms else axes
    style_axes(ax_l, cfg)
    ax_l.bar(x, tpc_mean, yerr=tpc_std, capsize=4, width=0.5, color="#2B5B84", edgecolor="black", linewidth=0.6)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(labels)
    ax_l.set_xlabel("Algorithm", labelpad=cfg.labelpad)
    ax_l.set_ylabel("Total Project Cost (CNY)", labelpad=cfg.labelpad)

    if has_ms:
        ax_r = axes[1]
        style_axes(ax_r, cfg)
        ms_mean = np.array([_safe_float(r.get("makespan_mean", 0.0)) for r in summary_rows])
        ms_std = np.array([_safe_float(r.get("makespan_std", 0.0)) for r in summary_rows])
        ax_r.bar(x, ms_mean, yerr=ms_std, capsize=4, width=0.5, color="#E69F00", edgecolor="black", linewidth=0.6)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(labels)
        ax_r.set_xlabel("Algorithm", labelpad=cfg.labelpad)
        ax_r.set_ylabel("Makespan (h)", labelpad=cfg.labelpad)

    return _save_fig(fig, out_path, cfg)


def _plot_multi_run_convergence(
    run_dirs: Sequence[Union[str, Path]],
    out_dir: Path,
    cfg: PlotConfig,
) -> List[Path]:
    saved: List[Path] = []
    fig_tpc, ax_tpc = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax_tpc, cfg)
    fig_ret, ax_ret = plt.subplots(figsize=cfg.figsize, constrained_layout=True)
    style_axes(ax_ret, cfg)

    tpc_count = 0
    ret_count = 0
    for rd in run_dirs:
        rd_path = Path(rd)
        label = rd_path.name
        snap_path = rd_path / "config_snapshot.json"
        if snap_path.exists():
            try:
                with snap_path.open("r", encoding="utf-8") as f:
                    snap = json.load(f)
                if isinstance(snap, dict) and snap.get("algo_name"):
                    label = f"{snap['algo_name']} (seed={snap.get('seed', '?')})"
            except Exception:
                pass

        csv_path = rd_path / "logs" / "train_metrics.csv"
        fields, rows = _read_csv_rows(csv_path)
        if not rows or "update_iter" not in fields:
            continue
        if "eval_tpc" in fields:
            xs, ys = _extract_numeric_series(rows, "update_iter", "eval_tpc")
            if xs.size > 0:
                ax_tpc.plot(xs, ys, linewidth=cfg.main_lw, label=label)
                tpc_count += 1
        if "mean_ep_return" in fields:
            xs, ys = _extract_numeric_series(rows, "update_iter", "mean_ep_return")
            if xs.size > 0:
                ax_ret.plot(xs, ys, linewidth=cfg.main_lw, label=label)
                ret_count += 1

    if tpc_count > 0:
        ax_tpc.set_xlabel("Update Iteration", labelpad=cfg.labelpad)
        ax_tpc.set_ylabel("Eval True TPC (CNY)", labelpad=cfg.labelpad)
        ax_tpc.legend(frameon=False, loc="best")
        saved.append(_save_fig(fig_tpc, out_dir / "comparison_convergence_tpc.png", cfg))
    else:
        plt.close(fig_tpc)

    if ret_count > 0:
        ax_ret.set_xlabel("Update Iteration", labelpad=cfg.labelpad)
        ax_ret.set_ylabel("Mean Episode Return (-)", labelpad=cfg.labelpad)
        ax_ret.legend(frameon=False, loc="best")
        saved.append(_save_fig(fig_ret, out_dir / "comparison_convergence_return.png", cfg))
    else:
        plt.close(fig_ret)

    return saved


def plot_benchmark_comparison(
    results_dir: Union[str, Path] = "results",
    out_dir: Union[str, Path] = "results/comparison_figures",
    run_dirs: Optional[Sequence[Union[str, Path]]] = None,
    style_overrides: Optional[Dict[str, Any]] = None,
) -> List[Path]:
    """Generate cross-algorithm comparison figures from benchmark CSVs and optional run_dirs."""
    cfg = apply_plot_style(style_overrides=style_overrides)
    res_path = Path(results_dir)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    summary_csv = res_path / "benchmark_summary.csv"
    summary_fields, summary_rows = _read_csv_rows(summary_csv)
    if summary_rows:
        p_cost = _plot_summary_cost_stacked(summary_rows, summary_fields, target_dir / "comparison_cost_breakdown.png", cfg)
        if p_cost is not None:
            saved.append(p_cost)
        p_tpc = _plot_summary_tpc_makespan(summary_rows, summary_fields, target_dir / "comparison_tpc_makespan.png", cfg)
        if p_tpc is not None:
            saved.append(p_tpc)
    else:
        print(f"[Plotter] Info: {summary_csv} missing or empty; skipping summary comparison plots.")

    if run_dirs:
        saved.extend(_plot_multi_run_convergence(run_dirs, target_dir, cfg))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication-grade OMW figures.")
    parser.add_argument("--run-dir", type=str, default="", help="Single run directory under results/.")
    parser.add_argument("--compare", action="store_true", help="Generate cross-algorithm benchmark comparison figures.")
    parser.add_argument("--results-dir", type=str, default="results", help="Root results directory.")
    parser.add_argument("--out-dir", type=str, default="results/comparison_figures", help="Output dir for comparison figures.")
    parser.add_argument("--run-dirs", nargs="*", default=None, help="Optional run dirs for convergence overlay.")
    parser.add_argument("--dpi", type=int, default=600, help="Export DPI (600-1200).")
    args = parser.parse_args()

    overrides: Dict[str, Any] = {"dpi": args.dpi}
    if args.run_dir:
        outs = plot_run_figures(args.run_dir, style_overrides=overrides)
        print(f"[Plotter] Generated {len(outs)} run figure(s) in {Path(args.run_dir) / 'figures'}")
    if args.compare or args.run_dirs:
        outs = plot_benchmark_comparison(
            results_dir=args.results_dir,
            out_dir=args.out_dir,
            run_dirs=args.run_dirs,
            style_overrides=overrides,
        )
        print(f"[Plotter] Generated {len(outs)} comparison figure(s) in {args.out_dir}")


if __name__ == "__main__":
    main()
