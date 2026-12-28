"""推理期状态驱动的滚动时间窗规划器：从现场快照毫秒级推演并输出 P50/P90 三方协同与塔吊预约窗。"""

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from agents.base_policy import BasePolicy
from agents.heuristic_agent import HeuristicAgent
from config.env_config import EnvConfig
from config.perturbation_schema import PerturbationConfig, load_perturbation_json
from config.scenario_schema import load_scenario_json
from env.state_arrays import STATUS_DONE
from env_wrappers.stochastic_engine import make_omw_env


def _rollout_collect_events(
    base_env: Any,
    snapshot: Dict[str, Any],
    policy: BasePolicy,
    seed: int,
    force_deterministic: bool,
) -> Dict[str, Any]:
    """在克隆副本上单轨前瞻推演，采集剩余构件的 PA 投产、TA 发车与 AA 吊装时刻。"""
    c_env = base_env.clone_from_snapshot(
        snapshot, seed=seed, force_deterministic=force_deterministic
    )
    pa_starts: Dict[int, float] = {}
    ta_dispatches: List[float] = []
    aa_hoist_starts: Dict[int, float] = {}
    aa_hoist_ends: Dict[int, float] = {}

    orig_apply = c_env.engine.apply_action

    def _hook_apply(agent_id: str, entity_id: int, action: int) -> float:
        t_now = float(c_env.engine.state.t_now)
        if agent_id == "PA" and action > 0:
            win = c_env.engine.state.get_rolling_window()
            item_id = int(win[action - 1])
            if item_id >= 0:
                pa_starts[item_id] = t_now
        elif agent_id == "TA" and action > 0:
            ta_dispatches.append(t_now)
        elif agent_id == "AA" and action in (1, 3):
            st = c_env.engine.state
            item_id = st.select_best_jit_item() if action == 1 else st.select_best_buf_item()
            if item_id >= 0:
                aa_hoist_starts[item_id] = t_now
                aa_hoist_ends[item_id] = t_now + float(st.hoist_time[item_id])
        return orig_apply(agent_id, entity_id, action)

    c_env.engine.apply_action = _hook_apply  # type: ignore[method-assign]
    policy.reset_episode()
    if hasattr(policy, "bind_env"):
        policy.bind_env(c_env)

    ag = c_env.current_agent
    obs = c_env.current_obs
    mask = c_env.current_mask
    while ag is not None:
        act = policy.select_action(ag, obs, mask, deterministic=True)
        ag, _, _ = c_env.step(ag, act)
        if ag is not None:
            obs, mask = c_env.current_obs, c_env.current_mask

    return {
        "total_cost": float(c_env.engine.total_cost),
        "makespan_h": float(c_env.engine.state.t_now),
        "completed": bool(not c_env.engine.state.has_unfinished_items()),
        "pa_starts": pa_starts,
        "ta_dispatches": ta_dispatches,
        "aa_hoist_starts": aa_hoist_starts,
        "aa_hoist_ends": aa_hoist_ends,
    }


class RollingTimeWindowPlanner:
    """数字孪生前瞻规划器：输入现场状态快照，输出 P50 期望窗与 P90 抗风险缓冲预约计划表。"""

    def __init__(self, n_mc: int = 50, seed_start: int = 5000) -> None:
        self.n_mc = max(1, int(n_mc))
        self.seed_start = int(seed_start)

    def plan_from_env(
        self,
        env: Any,
        policy: BasePolicy,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """从当前环境快照运行 1 轨确定性 + n_mc 轨蒙特卡洛前瞻，聚合三方执行与塔吊预约时间窗。"""
        t0 = time.perf_counter()
        snap = snapshot if snapshot is not None else env.save_state()
        t_snap = float(snap["state"]["t_now"])
        n_items = int(env.scenario.n_items)
        unfinished = [
            i for i in range(n_items) if int(snap["state"]["status"][i]) != STATUS_DONE
        ]

        det_res = _rollout_collect_events(
            env, snap, policy, seed=self.seed_start, force_deterministic=True
        )
        mc_results = [
            _rollout_collect_events(
                env, snap, policy, seed=self.seed_start + 1 + k, force_deterministic=False
            )
            for k in range(self.n_mc)
        ]

        # 聚合每块剩余构件的 P50 / P90 吊装与投产时间窗
        item_windows: List[Dict[str, Any]] = []
        for item_id in unfinished:
            h_starts = [
                r["aa_hoist_starts"][item_id]
                for r in mc_results
                if item_id in r["aa_hoist_starts"]
            ]
            h_ends = [
                r["aa_hoist_ends"][item_id]
                for r in mc_results
                if item_id in r["aa_hoist_ends"]
            ]
            p_starts = [
                r["pa_starts"][item_id] for r in mc_results if item_id in r["pa_starts"]
            ]
            if not h_starts:
                continue
            item_windows.append(
                {
                    "item_id": int(item_id),
                    "pa_start_p50_h": round(float(np.percentile(p_starts, 50)), 2) if p_starts else None,
                    "hoist_start_det_h": round(float(det_res["aa_hoist_starts"].get(item_id, h_starts[0])), 2),
                    "hoist_start_p50_h": round(float(np.percentile(h_starts, 50)), 2),
                    "hoist_end_p50_h": round(float(np.percentile(h_ends, 50)), 2),
                    "hoist_start_p90_h": round(float(np.percentile(h_starts, 90)), 2),
                    "hoist_end_p90_h": round(float(np.percentile(h_ends, 90)), 2),
                }
            )

        item_windows.sort(key=lambda w: w["hoist_start_p50_h"])
        # 将连续间隔 <= 12h 的吊装合并为塔吊 PC 专项班组预约时间窗
        crane_bookings: List[Dict[str, float]] = []
        for w in item_windows:
            s50, e50 = w["hoist_start_p50_h"], w["hoist_end_p50_h"]
            s90, e90 = w["hoist_start_p90_h"], w["hoist_end_p90_h"]
            if not crane_bookings or (s50 - crane_bookings[-1]["p50_end_h"]) > 12.0:
                crane_bookings.append(
                    {
                        "p50_start_h": s50,
                        "p50_end_h": e50,
                        "p90_start_h": min(s50, s90),
                        "p90_end_h": max(e50, e90),
                        "n_items": 1,
                    }
                )
            else:
                crane_bookings[-1]["p50_end_h"] = max(crane_bookings[-1]["p50_end_h"], e50)
                crane_bookings[-1]["p90_end_h"] = max(crane_bookings[-1]["p90_end_h"], e90)
                crane_bookings[-1]["n_items"] += 1

        mc_tpcs = [r["total_cost"] for r in mc_results]
        mc_ms = [r["makespan_h"] for r in mc_results]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "snapshot_t_now_h": round(t_snap, 2),
            "unfinished_count": len(unfinished),
            "n_mc": self.n_mc,
            "planning_time_ms": round(elapsed_ms, 2),
            "det_tpc": round(det_res["total_cost"], 2),
            "mc_tpc_p50": round(float(np.percentile(mc_tpcs, 50)), 2),
            "mc_tpc_p90": round(float(np.percentile(mc_tpcs, 90)), 2),
            "mc_makespan_p50_h": round(float(np.percentile(mc_ms, 50)), 2),
            "mc_makespan_p90_h": round(float(np.percentile(mc_ms, 90)), 2),
            "crane_booking_windows": crane_bookings,
            "item_windows": item_windows,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RollingTimeWindowPlanner demo from snapshot.")
    parser.add_argument("--scenario", type=str, default="configs/scenarios/base_26.json")
    parser.add_argument("--perturbation", type=str, default="configs/perturbations/full_stochastic_severe.json")
    parser.add_argument("--mc", type=int, default=50)
    parser.add_argument("--out-dir", "--out_dir", dest="out_dir", type=str, default="results/_smoke_tmp/planner")
    args = parser.parse_args()

    scenario = load_scenario_json(args.scenario)
    pert: Optional[PerturbationConfig] = load_perturbation_json(args.perturbation) if args.perturbation else None
    cfg = EnvConfig(crane_billing_mode="s_curve", c_starve=350.0, starve_buf_h=4.0)
    env = make_omw_env(scenario=scenario, cfg=cfg, perturbation=pert)
    policy = HeuristicAgent(k_window=cfg.k_window)
    env.reset(seed=0, progress=1.0)

    planner = RollingTimeWindowPlanner(n_mc=args.mc)
    plan = planner.plan_from_env(env, policy)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scenario.name}_rolling_plan.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
    print(
        f"[Planner] {scenario.name} | n_mc={plan['n_mc']} | {plan['planning_time_ms']:.1f} ms | "
        f"bookings={len(plan['crane_booking_windows'])} | P50_TPC={plan['mc_tpc_p50']:.1f} -> {out_path}"
    )


if __name__ == "__main__":
    main()
