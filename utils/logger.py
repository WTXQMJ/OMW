"""Lightweight training and standardized CSV benchmark logger."""

import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.env_config import LOG_DIR, ensure_dirs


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

    def close(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None
