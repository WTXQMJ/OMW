"""Lightweight training and standardized CSV benchmark logger."""

import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config.env_config import LOG_DIR, RESULTS_DIR, ensure_dirs


BENCHMARK_COLUMNS: List[str] = [
    "timestamp",
    "policy_name",
    "scenario_name",
    "episodes",
    "mean_tpc",
    "std_tpc",
    "completion_rate",
    "mean_makespan_h",
    "wait_ratio",
    "mean_valid_steps",
    "cost_setup",
    "cost_trip",
    "cost_hold",
    "cost_demurrage",
    "cost_site_occ",
    "cost_crane_idle",
    "cost_deadline",
    "mean_trunc_fail_penalty",
    "checkpoint",
]

TRAIN_METRICS_COLUMNS: List[str] = [
    "update_iter",
    "total_episodes",
    "progress",
    "alpha",
    "soft_mask_on",
    "mean_ep_return",
    "eval_tpc",
    "eval_makespan",
    "eval_completion_rate",
    "pa_actor_loss",
    "ta_actor_loss",
    "aa_actor_loss",
    "critic_loss",
    "entropy",
    "approx_kl",
    "pa_wait_ratio",
    "ta_hold_ratio",
    "aa_idle_ratio",
]

BENCHMARK_RAW_COLUMNS: List[str] = [
    "algo_name",
    "cost_setup",
    "cost_trip",
    "cost_hold",
    "cost_site_occ",
    "cost_demurrage",
    "cost_crane_idle",
    "cost_deadline",
    "cost_fail_penalty",
    "tpc",
    "makespan",
    "completion_rate",
    "on_time_rate",
    "inference_time_s",
    "jit_hoist_ratio",
    "mold_switch_count",
    "total_trips",
    "pa_wait_ratio",
    "ta_hold_ratio",
    "aa_idle_ratio",
    "scenario_name",
    "seed",
    "eval_mode",
    "run_dir",
    "timestamp",
]

BENCHMARK_SUMMARY_COLUMNS: List[str] = [
    "algo_name",
    "cost_setup_mean",
    "cost_trip_mean",
    "cost_hold_mean",
    "cost_site_occ_mean",
    "cost_demurrage_mean",
    "cost_crane_idle_mean",
    "cost_deadline_mean",
    "tpc_mean",
    "tpc_std",
    "makespan_mean",
    "makespan_std",
    "completion_rate",
    "on_time_rate",
    "inference_time_s_mean",
    "jit_hoist_ratio_mean",
    "mold_switch_count_mean",
    "total_trips_mean",
    "pa_wait_ratio_mean",
    "ta_hold_ratio_mean",
    "aa_idle_ratio_mean",
    "scenario_name",
    "num_runs",
    "latest_run_dir",
    "updated_at",
]


class BenchmarkLogger:
    """Handles console output, JSONL training logs, optional WandB, and benchmark CSV."""

    def __init__(
        self,
        run_name: str = "omw_run",
        log_dir: Optional[Path] = None,
        use_wandb: bool = False,
        wandb_project: str = "omw-marl",
        wandb_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        ensure_dirs()
        self.run_name = run_name
        self.log_dir = Path(log_dir) if log_dir is not None else LOG_DIR
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.train_log_path = self.log_dir / f"{run_name}_train.jsonl"
        self.train_metrics_csv_path = self.log_dir / "train_metrics.csv"
        self.benchmark_csv_path = self.log_dir / "benchmark_results.csv"

        self._wandb = None
        if use_wandb:
            try:
                import wandb  # type: ignore

                wandb.init(
                    project=wandb_project,
                    name=run_name,
                    config=wandb_config or {},
                )
                self._wandb = wandb
            except ImportError:
                print("[Logger] wandb not installed; continuing with local logs only.")

    def log_train(self, step: int, metrics: Dict[str, Any]) -> None:
        """Append a JSONL training record and optionally log to WandB."""
        record = {"step": step, "timestamp": datetime.now().isoformat(timespec="seconds")}
        record.update(metrics)
        with self.train_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def log_train_metrics(self, row: Dict[str, Any]) -> Path:
        """Append one PPO update row to {run_dir}/logs/train_metrics.csv."""
        target = self.train_metrics_csv_path
        target.parent.mkdir(parents=True, exist_ok=True)
        write_header = not target.exists() or target.stat().st_size == 0
        with target.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=TRAIN_METRICS_COLUMNS, extrasaction="ignore"
            )
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        return target

    def log_benchmark(
        self, row: Dict[str, Any], csv_path: Optional[Path] = None
    ) -> Path:
        """Append one standardized evaluation row to benchmark_results.csv."""
        target = Path(csv_path) if csv_path is not None else self.benchmark_csv_path
        target.parent.mkdir(parents=True, exist_ok=True)
        write_header = not target.exists() or target.stat().st_size == 0

        full_row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            **row,
        }
        with target.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=BENCHMARK_COLUMNS, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(full_row)
        return target

    def log_benchmark_dual(
        self,
        raw_row: Dict[str, Any],
        results_dir: Optional[Path] = None,
    ) -> Tuple[Path, Path]:
        """Append one row to results/benchmark_raw.csv and rebuild results/benchmark_summary.csv."""
        base_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
        base_dir.mkdir(parents=True, exist_ok=True)
        raw_path = base_dir / "benchmark_raw.csv"
        summary_path = base_dir / "benchmark_summary.csv"

        write_header = not raw_path.exists() or raw_path.stat().st_size == 0
        full_raw = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "cost_fail_penalty": 0.0,
            **raw_row,
        }
        with raw_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=BENCHMARK_RAW_COLUMNS, extrasaction="ignore"
            )
            if write_header:
                writer.writeheader()
            writer.writerow(full_raw)

        self.rebuild_benchmark_summary(raw_path=raw_path, summary_path=summary_path)
        return raw_path, summary_path

    @staticmethod
    def rebuild_benchmark_summary(
        raw_path: Optional[Path] = None,
        summary_path: Optional[Path] = None,
    ) -> Path:
        """Aggregate benchmark_raw.csv by (algo_name, scenario_name) into benchmark_summary.csv."""
        src = Path(raw_path) if raw_path is not None else (RESULTS_DIR / "benchmark_raw.csv")
        dst = Path(summary_path) if summary_path is not None else (RESULTS_DIR / "benchmark_summary.csv")
        dst.parent.mkdir(parents=True, exist_ok=True)

        grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
        if src.exists() and src.stat().st_size > 0:
            with src.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    key = (row.get("algo_name", ""), row.get("scenario_name", ""))
                    grouped.setdefault(key, []).append(row)

        def _col_vals(rows: List[Dict[str, str]], col: str) -> List[float]:
            vals: List[float] = []
            for r in rows:
                v = r.get(col, "")
                if v not in ("", None):
                    try:
                        vals.append(float(v))
                    except ValueError:
                        pass
            return vals

        def _mean(rows: List[Dict[str, str]], col: str) -> float:
            vals = _col_vals(rows, col)
            return float(np.mean(vals)) if vals else 0.0

        def _std(rows: List[Dict[str, str]], col: str) -> float:
            vals = _col_vals(rows, col)
            return float(np.std(vals, ddof=0)) if vals else 0.0

        updated_at = datetime.now().isoformat(timespec="seconds")
        summary_rows: List[Dict[str, Any]] = []
        for (algo_name, scenario_name) in sorted(grouped.keys()):
            rows = grouped[(algo_name, scenario_name)]
            non_empty_dirs = [r.get("run_dir", "") for r in rows if r.get("run_dir", "")]
            latest_run_dir = non_empty_dirs[-1] if non_empty_dirs else ""
            summary_rows.append(
                {
                    "algo_name": algo_name,
                    "cost_setup_mean": _mean(rows, "cost_setup"),
                    "cost_trip_mean": _mean(rows, "cost_trip"),
                    "cost_hold_mean": _mean(rows, "cost_hold"),
                    "cost_site_occ_mean": _mean(rows, "cost_site_occ"),
                    "cost_demurrage_mean": _mean(rows, "cost_demurrage"),
                    "cost_crane_idle_mean": _mean(rows, "cost_crane_idle"),
                    "cost_deadline_mean": _mean(rows, "cost_deadline"),
                    "tpc_mean": _mean(rows, "tpc"),
                    "tpc_std": _std(rows, "tpc"),
                    "makespan_mean": _mean(rows, "makespan"),
                    "makespan_std": _std(rows, "makespan"),
                    "completion_rate": _mean(rows, "completion_rate"),
                    "on_time_rate": _mean(rows, "on_time_rate"),
                    "inference_time_s_mean": _mean(rows, "inference_time_s"),
                    "jit_hoist_ratio_mean": _mean(rows, "jit_hoist_ratio"),
                    "mold_switch_count_mean": _mean(rows, "mold_switch_count"),
                    "total_trips_mean": _mean(rows, "total_trips"),
                    "pa_wait_ratio_mean": _mean(rows, "pa_wait_ratio"),
                    "ta_hold_ratio_mean": _mean(rows, "ta_hold_ratio"),
                    "aa_idle_ratio_mean": _mean(rows, "aa_idle_ratio"),
                    "scenario_name": scenario_name,
                    "num_runs": len(rows),
                    "latest_run_dir": latest_run_dir,
                    "updated_at": updated_at,
                }
            )

        with dst.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=BENCHMARK_SUMMARY_COLUMNS, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(summary_rows)
        return dst

    def close(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None
