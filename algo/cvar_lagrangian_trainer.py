"""
[FILE_MANIFEST]
Algorithm       : CVaR-R-Base-L (Smooth Sliding-Window CVaR + Residual-GRU + Lagrangian Deadline Constraint)
Role            : Phase 3 风险敏感最终完全体（第 3 档：W=64 平滑 CVaR 尾部风险重加权 + 拉格朗日工期乘子）
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/stochastic_engine.py, env_wrappers/omw_aec_env.py
  - algo/base_trainer.py, algo/recurrent_trainer.py, algo/registry.py
  - models/recurrent_nets.py
  - utils/runtime_guard.py, utils/logger.py, utils/plotter.py
Dedicated Files :
  - algo/cvar_lagrangian_trainer.py
Outputs         :
  - results/cvar_r_base_l*_{ts}/checkpoints/{latest.pt, best_tpc.pt}
  - results/cvar_r_base_l*_{ts}/logs/{train_metrics.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

CVaR-R-Base-L 风险敏感训练器：在残差 GRU 基础上叠加 W=64 滑动窗平滑 CVaR 尾部重加权与拉格朗日工期约束乘子。
"""

from collections import deque
import math
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Union

import numpy as np
import torch

from algo.recurrent_trainer import RecurrentPolicy, RecurrentStochTrainer
from algo.registry import register_algo
from config.env_config import EnvConfig
from config.train_config import TrainConfig


class CVaRLagrangianPolicy(RecurrentPolicy):
    """CVaR-R-Base-L 策略封装（与 R-Base 共享残差 GRU + PA Pointer Head + PopArt 架构）。"""


class CVaRLagrangianTrainer(RecurrentStochTrainer):
    """最终风险敏感完全体：滑动窗口 W=64 平滑 CVaR 优势重加权 + 拉格朗日工期对偶乘子 lambda>=0。"""

    def __init__(
        self,
        policy: CVaRLagrangianPolicy,
        train_cfg: TrainConfig,
        env_cfg: EnvConfig,
        obs_spec: Optional[Dict[str, Any]] = None,
        cvar_beta: float = 0.95,
        cvar_window_size: int = 64,
        cvar_w_min: float = 0.35,
        lagrangian_lr: float = 0.015,
        lagrangian_max: float = 1.5,
        deadline_viol_target: float = 0.05,
    ) -> None:
        super().__init__(
            policy=policy,
            train_cfg=train_cfg,
            env_cfg=env_cfg,
            obs_spec=obs_spec,
        )
        self.cvar_beta = float(cvar_beta)
        self.cvar_window_size = max(8, int(cvar_window_size))
        self.cvar_w_min = float(cvar_w_min)
        self.lagrangian_lr = float(lagrangian_lr)
        self.lagrangian_max = float(lagrangian_max)
        self.deadline_viol_target = float(deadline_viol_target)

        # W=64 滑动窗口存储最近真实回合 TPC 以稳定估计 CVaR 分位阈值 q_beta
        self._tpc_window: Deque[float] = deque(maxlen=self.cvar_window_size)
        self.lambda_dual: float = 0.0

    def _compute_episode_advantage_weights(
        self, episodes: List[Dict[str, Any]]
    ) -> List[float]:
        """基于 W=64 滑动窗平滑 CVaR 公式计算各回合优势权重并归一化至均值 1.0。"""
        if not episodes:
            return []
        for ep in episodes:
            self._tpc_window.append(float(ep["tpc"]))

        arr = np.asarray(list(self._tpc_window), dtype=np.float64)
        q_beta = float(np.quantile(arr, self.cvar_beta))
        tau_cvar = max(float(np.std(arr)), 1.0)

        raw_weights: List[float] = []
        for ep in episodes:
            z = np.clip((float(ep["tpc"]) - q_beta) / tau_cvar, -20.0, 20.0)
            sig = 1.0 / (1.0 + math.exp(-float(z)))
            w_e = self.cvar_w_min + (1.0 - self.cvar_w_min) * sig
            raw_weights.append(w_e)

        mean_w = float(np.mean(raw_weights))
        if mean_w <= 1e-8:
            return [1.0 for _ in episodes]
        return [w / mean_w for w in raw_weights]

    def _terminal_reward_adjustment(self, ep_meta: Dict[str, Any]) -> float:
        """训练期按当前拉格朗日对偶乘子 lambda 注入超期/未完工软惩罚（Eval 严禁介入）。"""
        if self.lambda_dual <= 0.0:
            return 0.0
        t_dead = max(1.0, float(ep_meta["t_deadline"]))
        over_ratio = max(0.0, (float(ep_meta["makespan"]) - t_dead) / t_dead)
        uncompleted_pen = 1.0 if not bool(ep_meta["completed"]) else 0.0
        return -float(self.lambda_dual) * (over_ratio + uncompleted_pen)

    def _post_update_hook(self, episodes: List[Dict[str, Any]]) -> Dict[str, float]:
        """按本批工期违约率对拉格朗日乘子执行投影对偶上升（lambda in [0, lambda_max]）。"""
        if not episodes:
            return {"lambda_dual": float(self.lambda_dual), "deadline_viol_rate": 0.0}
        viol_rate = float(
            np.mean([0.0 if bool(ep["on_time"]) else 1.0 for ep in episodes])
        )
        self.lambda_dual = float(
            np.clip(
                self.lambda_dual
                + self.lagrangian_lr * (viol_rate - self.deadline_viol_target),
                0.0,
                self.lagrangian_max,
            )
        )
        return {
            "lambda_dual": float(self.lambda_dual),
            "deadline_viol_rate": float(viol_rate),
        }

    def save_checkpoint(
        self,
        path: Union[str, Path],
        episode: int,
        progress: float,
        best_eval_tpc: float = float("inf"),
        update_iter: int = 0,
        **extra_meta: Any,
    ) -> None:
        super().save_checkpoint(
            path,
            episode=episode,
            progress=progress,
            best_eval_tpc=best_eval_tpc,
            update_iter=update_iter,
            **extra_meta,
        )
        # 附加保存 CVaR 滑动窗与拉格朗日乘子状态，确保断点续训完全等价
        target = Path(path)
        payload = torch.load(target, map_location="cpu", weights_only=False)
        payload["cvar_state"] = {
            "tpc_window": list(self._tpc_window),
            "lambda_dual": float(self.lambda_dual),
        }
        torch.save(payload, target)

    def load_checkpoint(
        self,
        path: Union[str, Path],
        restore_rng: bool = True,
        strict: bool = True,
    ) -> Dict[str, Any]:
        meta = super().load_checkpoint(path, restore_rng=restore_rng, strict=strict)
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        cvar_st = payload.get("cvar_state")
        if isinstance(cvar_st, dict):
            self._tpc_window = deque(
                [float(x) for x in cvar_st.get("tpc_window", [])],
                maxlen=self.cvar_window_size,
            )
            self.lambda_dual = float(cvar_st.get("lambda_dual", 0.0))
        return meta


register_algo(
    name="cvar_r_base_l",
    trainer_cls=CVaRLagrangianTrainer,
    policy_cls=CVaRLagrangianPolicy,
    requires_joint_cache=False,
    paradigm="risk_sensitive",
    description="Phase 3 Tier-3 CVaR-R-Base-L: smooth W=64 CVaR + Residual-GRU + Lagrangian deadline dual.",
)
