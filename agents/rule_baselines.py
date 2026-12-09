"""
[FILE_MANIFEST]
Algorithm       : Composite Rule Baselines & 36-Grid Screening (Best-Rule / Naive-FIFO)
Role            : Phase 1A 传统工业调度规则全组合预筛与强规则基线定标
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/omw_aec_env.py
  - agents/base_policy.py
Dedicated Files :
  - agents/rule_baselines.py
Outputs         :
  - results/rule_grid_screening.csv (或隔离测试目录)
  - configs/best_rule_config.json
[/FILE_MANIFEST]

PA(4)×TA(3)×AA(3)=36 组工业调度固定规则组合策略与全组合穷举网格预筛器。
"""

import csv
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from agents.base_policy import BasePolicy
from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig, apply_scenario_cost_rates
from env_wrappers.omw_aec_env import OMWAECEnv


PA_RULES: Tuple[str, ...] = ("fifo", "spt", "edd", "mold_match")
TA_RULES: Tuple[str, ...] = ("urgent_jit", "full_batch", "kanban")
AA_RULES: Tuple[str, ...] = ("jit_first", "truck_release", "buffer_clear")


def _fallback_legal(mask: np.ndarray, preferred: Sequence[int]) -> int:
    """按优先顺序返回首个合法动作，彻底杜绝非法动作越界。"""
    for act in preferred:
        if 0 <= act < len(mask) and int(mask[act]) == 1:
            return int(act)
    legal = np.flatnonzero(mask == 1)
    if len(legal) == 0:
        raise ValueError(f"检测到全 0 非法动作掩码: {mask}")
    return int(legal[0])


class CompositeRulePolicy(BasePolicy):
    """三方参数化工业调度规则组合策略（仅物理 FIFO 需只读绑定 item_id，其余严守局部观测）。"""

    def __init__(
        self,
        pa_rule: str = "edd",
        ta_rule: str = "kanban",
        aa_rule: str = "jit_first",
        k_window: int = 5,
    ) -> None:
        if pa_rule not in PA_RULES:
            raise ValueError(f"未知 PA 规则 '{pa_rule}'，合法值: {PA_RULES}")
        if ta_rule not in TA_RULES:
            raise ValueError(f"未知 TA 规则 '{ta_rule}'，合法值: {TA_RULES}")
        if aa_rule not in AA_RULES:
            raise ValueError(f"未知 AA 规则 '{aa_rule}'，合法值: {AA_RULES}")

        self.pa_rule = pa_rule
        self.ta_rule = ta_rule
        self.aa_rule = aa_rule
        self.k_window = int(k_window)
        self._env_ref: Optional[Any] = None

    @property
    def rule_name(self) -> str:
        """返回紧凑规则组合标识名。"""
        return f"rule_{self.pa_rule}_{self.ta_rule}_{self.aa_rule}"

    def bind_env(self, env: Any) -> None:
        """绑定只读环境引用以支持物理订单顺序 FIFO 规则。"""
        self._env_ref = env

    def _get_state_ref(self) -> Optional[Any]:
        """安全提取底层只读 StateArrays 引用。"""
        if self._env_ref is None:
            return None
        base = getattr(self._env_ref, "unwrapped", self._env_ref)
        eng = getattr(base, "engine", None)
        return getattr(eng, "state", None) if eng is not None else None

    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> int:
        """按当前智能体分发至对应固定规则并保证返回合法动作。"""
        if agent_id == "PA":
            return self._select_pa(obs, mask)
        if agent_id == "TA":
            return self._select_ta(obs, mask)
        if agent_id == "AA":
            return self._select_aa(obs, mask)
        raise ValueError(f"Unknown agent_id: {agent_id}")

    def _select_pa(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """执行 PA 生产排产规则（fifo / spt / edd / mold_match）。"""
        # 从观测末尾提取 K*4 槽位矩阵，同时兼容 mode_b (27维) 与 mode_a (52维)
        slots = np.asarray(obs, dtype=np.float32)[-4 * self.k_window :].reshape(
            self.k_window, 4
        )
        valid_slots = [k for k in range(self.k_window) if int(mask[k + 1]) == 1]
        if not valid_slots:
            return _fallback_legal(mask, (0,))

        if self.pa_rule == "fifo":
            state = self._get_state_ref()
            if state is not None:
                win = state.get_rolling_window(self.k_window)
                best_k = min(
                    valid_slots,
                    key=lambda k: (
                        int(win[k]) if int(win[k]) >= 0 else 10**9,
                        k,
                    ),
                )
                return best_k + 1
            return valid_slots[0] + 1

        if self.pa_rule == "spt":
            best_k = min(
                valid_slots,
                key=lambda k: (float(slots[k, 0]), float(slots[k, 3]), k),
            )
            return best_k + 1

        if self.pa_rule == "edd":
            best_k = min(
                valid_slots,
                key=lambda k: (
                    float(slots[k, 3]),
                    0 if float(slots[k, 1]) > 0.5 else 1,
                    k,
                ),
            )
            return best_k + 1

        # mold_match: 优先同模成组省换模费，同模内按交期松弛度排序
        best_k = min(
            valid_slots,
            key=lambda k: (
                0 if float(slots[k, 1]) > 0.5 else 1,
                float(slots[k, 3]),
                k,
            ),
        )
        return best_k + 1

    def _select_ta(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """执行 TA 运输发车规则（urgent_jit / full_batch / kanban）。"""
        urgent_load = float(obs[1])
        consol_load = float(obs[2])
        site_buf_free = float(obs[4])
        urgent_min_slack = float(obs[7])

        if self.ta_rule == "urgent_jit":
            if int(mask[1]) == 1:
                return 1
            return _fallback_legal(mask, (0, 2, 1))

        if self.ta_rule == "full_batch":
            if int(mask[2]) == 1 and (
                consol_load >= 0.75 or urgent_min_slack <= 0.0 or int(mask[0]) == 0
            ):
                return 2
            if int(mask[1]) == 1 and (
                urgent_load >= 0.75 or urgent_min_slack <= 0.0 or int(mask[0]) == 0
            ):
                return 1
            return _fallback_legal(mask, (0, 2, 1))

        # kanban: 看板自适应平衡
        if site_buf_free <= 0.0:
            if int(mask[1]) == 1 and (
                urgent_load >= 0.5 or urgent_min_slack <= 0.1 or int(mask[0]) == 0
            ):
                return 1
            return _fallback_legal(mask, (0, 1, 2))

        if int(mask[2]) == 1 and (consol_load >= 0.7 or urgent_min_slack <= 0.1):
            return 2
        if int(mask[1]) == 1 and (urgent_load >= 0.7 or urgent_min_slack <= 0.1):
            return 1
        return _fallback_legal(mask, (0, 1, 2))

    def _select_aa(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """执行 AA 现场塔吊调度规则（jit_first / truck_release / buffer_clear）。"""
        site_buf_free = float(obs[1])
        head_truck_wait = float(obs[5])
        site_buf_shrink_dt = float(obs[6])

        if self.aa_rule == "jit_first":
            return _fallback_legal(mask, (1, 3, 2, 0))

        if self.aa_rule == "truck_release":
            # 队首压车达到 60 分钟免赔期 (1/24) 时优先卸车放车止损
            if head_truck_wait >= (1.0 / 24.0) and int(mask[2]) == 1:
                return 2
            return _fallback_legal(mask, (1, 3, 2, 0))

        # buffer_clear: 堆场满载或即将缩容时优先吊装堆场件腾出缓冲空位
        if (site_buf_free <= 0.0 or site_buf_shrink_dt < 0.3) and int(mask[3]) == 1:
            return 3
        return _fallback_legal(mask, (1, 3, 2, 0))


def build_naive_fifo_policy(k_window: int = 5) -> CompositeRulePolicy:
    """构造传统粗放流水对照基线（Naive-FIFO: fifo + full_batch + jit_first）。"""
    return CompositeRulePolicy(
        pa_rule="fifo",
        ta_rule="full_batch",
        aa_rule="jit_first",
        k_window=k_window,
    )


def save_best_rule_config(
    best_record: Dict[str, Any], out_path: Union[str, Path]
) -> Path:
    """将网格预筛锁定的 Best-Rule 配置持久化为 UTF-8 JSON。"""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        json.dump(best_record, f, indent=2, ensure_ascii=False)
    return dst


def load_best_rule_policy(
    config_path: Union[str, Path], k_window: int = 5
) -> CompositeRulePolicy:
    """从 best_rule_config.json 加载锁定的 Best-Rule 策略实例。"""
    src = Path(config_path)
    with src.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    return CompositeRulePolicy(
        pa_rule=str(cfg["pa_rule"]),
        ta_rule=str(cfg["ta_rule"]),
        aa_rule=str(cfg["aa_rule"]),
        k_window=k_window,
    )


def screen_rule_combinations(
    scenario: ScenarioConfig,
    env_cfg: Optional[EnvConfig] = None,
    eval_seed: int = 0,
    out_csv: Optional[Union[str, Path]] = None,
    best_config_path: Optional[Union[str, Path]] = None,
) -> Tuple[CompositeRulePolicy, List[Dict[str, Any]]]:
    """穷举评估 36 组 PA×TA×AA 固定规则组合，返回最优 Best-Rule 与全量排名表。"""
    base_cfg = env_cfg if env_cfg is not None else EnvConfig()
    eval_cfg = apply_scenario_cost_rates(
        replace(
            base_cfg,
            alpha_init=0.0,
            enable_mask_annealing=False,
            soft_mask_anneal_end=0.0,
            enable_invariants=False,
            enable_trace=False,
        ),
        scenario,
    )
    env = OMWAECEnv(
        scenario=scenario, cfg=eval_cfg, obs_mode="mode_b", sync_scenario_cfg=False
    )

    records: List[Dict[str, Any]] = []
    for pa_r in PA_RULES:
        for ta_r in TA_RULES:
            for aa_r in AA_RULES:
                pol = CompositeRulePolicy(
                    pa_rule=pa_r,
                    ta_rule=ta_r,
                    aa_rule=aa_r,
                    k_window=eval_cfg.k_window,
                )
                pol.bind_env(env)
                pol.reset_episode()

                t0 = time.perf_counter()
                ag, obs, mask, info = env.reset_async(seed=eval_seed, progress=1.0)
                while ag is not None:
                    assert obs is not None and mask is not None
                    act = pol.select_action(ag, obs, mask, deterministic=True)
                    ag, _, info = env.step_async(ag, act)
                    obs = info["next_obs"]
                    mask = info["next_mask"]
                infer_s = time.perf_counter() - t0

                is_comp = bool(info["terminated"]) and not bool(info["is_max_time_fail"])
                bd = info["cost_breakdown"]
                records.append(
                    {
                        "rank": 0,
                        "rule_name": pol.rule_name,
                        "pa_rule": pa_r,
                        "ta_rule": ta_r,
                        "aa_rule": aa_r,
                        "scenario_name": scenario.name,
                        "tpc": float(info["total_cost"]),
                        "makespan": float(info["t_now"]),
                        "completion_rate": 1.0 if is_comp else 0.0,
                        "on_time": 1.0
                        if (is_comp and float(info["t_now"]) <= scenario.t_deadline)
                        else 0.0,
                        "cost_setup": float(bd["setup"]),
                        "cost_trip": float(bd["trip"]),
                        "cost_hold": float(bd["hold"]),
                        "cost_site_occ": float(bd["site_occ"]),
                        "cost_demurrage": float(bd["demurrage"]),
                        "cost_crane_idle": float(bd["crane_idle"]),
                        "cost_deadline": float(bd["deadline"]),
                        "cost_fail_penalty": float(info["trunc_fail_penalty"]),
                        "inference_time_s": float(infer_s),
                    }
                )

    # 排序准则：100% 完工优先，其次真实 TPC 升序，再次工期升序
    records.sort(
        key=lambda r: (
            0 if r["completion_rate"] >= 1.0 else 1,
            r["tpc"],
            r["makespan"],
        )
    )
    for idx, rec in enumerate(records, start=1):
        rec["rank"] = idx

    if out_csv is not None:
        csv_path = Path(out_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(records[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    best_rec = records[0]
    if best_config_path is not None:
        save_best_rule_config(best_rec, best_config_path)

    best_policy = CompositeRulePolicy(
        pa_rule=str(best_rec["pa_rule"]),
        ta_rule=str(best_rec["ta_rule"]),
        aa_rule=str(best_rec["aa_rule"]),
        k_window=eval_cfg.k_window,
    )
    return best_policy, records
