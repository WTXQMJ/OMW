"""清理 benchmark_raw.csv 历史脏数据（旧 26_item 算例与 train_eval 中途评测行），先备份再重建 summary。"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import BenchmarkLogger  # noqa: E402

LEGACY_SCENARIOS = {"26_item"}
LEGACY_EVAL_MODES = {"train_eval"}


def _is_dirty(row: dict, drop_algos: set) -> bool:
    """判定一行是否为需剔除的脏记录。"""
    scen = (row.get("scenario_name") or "").strip()
    mode = (row.get("eval_mode") or "").strip()
    algo = (row.get("algo_name") or "").strip()
    if scen in LEGACY_SCENARIOS or mode in LEGACY_EVAL_MODES:
        return True
    return algo in drop_algos


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean legacy rows in benchmark_raw.csv and rebuild summary.")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--drop_algos", nargs="*", default=[], help="额外整体剔除的 algo_name。")
    parser.add_argument("--dry_run", action="store_true", help="仅打印将被剔除的行，不写盘。")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    raw_path = res_dir / "benchmark_raw.csv"
    if not raw_path.exists():
        print(f"[Clean] {raw_path} not found.")
        return

    with raw_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    drop_algos = set(args.drop_algos)
    kept = [r for r in rows if not _is_dirty(r, drop_algos)]
    dropped = [r for r in rows if _is_dirty(r, drop_algos)]
    for r in dropped:
        print(f"[Drop] algo={r.get('algo_name')} scen={r.get('scenario_name')} "
              f"mode={r.get('eval_mode')} tpc={r.get('tpc')} ts={r.get('timestamp')}")
    print(f"[Clean] {len(rows)} -> {len(kept)} rows ({len(dropped)} dropped)")
    if args.dry_run:
        return

    # 备份原表后覆盖写入并重建 summary
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = res_dir / f"benchmark_raw.backup_{ts}.csv"
    shutil.copy2(raw_path, backup)
    shutil.copy2(res_dir / "benchmark_summary.csv", res_dir / f"benchmark_summary.backup_{ts}.csv") \
        if (res_dir / "benchmark_summary.csv").exists() else None
    with raw_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    BenchmarkLogger.rebuild_benchmark_summary(raw_path=raw_path, summary_path=res_dir / "benchmark_summary.csv")
    print(f"[Clean] Backup -> {backup}; summary rebuilt.")


if __name__ == "__main__":
    main()
