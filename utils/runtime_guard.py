"""三道公共训练护栏：Runtime Guard 数值自愈、Degeneracy Monitor 退化诊断与 Post-Eval Gate 账本门禁。"""

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


COST_KEYS: Tuple[str, ...] = (
    "setup",
    "trip",
    "hold",
    "demurrage",
    "site_occ",
    "crane_idle",
    "deadline",
)


class RuntimeGuardAbortError(RuntimeError):
    """数值异常回滚超过最大允许次数时抛出的硬中止异常。"""


def find_nonfinite_param(
    named_modules: Dict[str, nn.Module], check_grad: bool = True
) -> Optional[str]:
    """扫描模块参数与梯度，返回首个出现 NaN/Inf 的精确模块与参数名。"""
    for mod_name, module in named_modules.items():
        for p_name, param in module.named_parameters():
            if not torch.isfinite(param.data).all():
                return f"{mod_name}.{p_name} (param NaN/Inf)"
            if check_grad and param.grad is not None and not torch.isfinite(param.grad).all():
                return f"{mod_name}.{p_name} (grad NaN/Inf)"
    return None


class RuntimeGuard:
    """数值自愈护栏：检测 Loss/梯度/Critic 输出异常，自动回滚健康检查点并减半学习率（最多 3 次）。"""

    def __init__(self, max_rollbacks: int = 3, lr_decay: float = 0.5) -> None:
        self.max_rollbacks = max(1, int(max_rollbacks))
        self.lr_decay = float(lr_decay)
        self.rollback_count: int = 0
        self.events: List[Dict[str, Any]] = []

    def check_health(
        self,
        losses: Dict[str, float],
        grad_norms: Optional[Dict[str, float]] = None,
        critic_outputs: Optional[Sequence[torch.Tensor]] = None,
        named_modules: Optional[Dict[str, nn.Module]] = None,
    ) -> Tuple[bool, str]:
        """校验单次更新的 Loss、梯度范数、Critic 输出与网络参数是否全部有限。"""
        for k, v in losses.items():
            if not math.isfinite(float(v)):
                loc = find_nonfinite_param(named_modules or {}, check_grad=True)
                detail = f"loss[{k}]={v}" + (f" | source={loc}" if loc else "")
                return False, detail

        if grad_norms:
            for k, g in grad_norms.items():
                if not math.isfinite(float(g)):
                    loc = find_nonfinite_param(named_modules or {}, check_grad=True)
                    detail = f"grad_norm[{k}]={g}" + (f" | source={loc}" if loc else "")
                    return False, detail

        if critic_outputs:
            for idx, tensor in enumerate(critic_outputs):
                if tensor is not None and not torch.isfinite(tensor).all():
                    loc = find_nonfinite_param(named_modules or {}, check_grad=False)
                    detail = f"critic_output[{idx}] NaN/Inf" + (
                        f" | source={loc}" if loc else ""
                    )
                    return False, detail

        if named_modules:
            bad_param = find_nonfinite_param(named_modules, check_grad=False)
            if bad_param is not None:
                return False, bad_param

        return True, ""

    def trigger_rollback(
        self,
        reason: str,
        latest_ckpt_path: Path,
        reload_fn: Callable[[Path], Any],
        optimizers: Sequence[torch.optim.Optimizer],
    ) -> Dict[str, Any]:
        """触发健康检查点回滚并将优化器学习率减半，超限则中止并报告精确病变参数。"""
        self.rollback_count += 1
        if self.rollback_count > self.max_rollbacks:
            msg = (
                f"[RUNTIME_GUARD][ABORT] NaN/Inf 回滚次数超限 "
                f"({self.rollback_count}/{self.max_rollbacks})，病变定位: {reason}"
            )
            print(msg)
            raise RuntimeGuardAbortError(msg)

        if not latest_ckpt_path.exists():
            msg = (
                f"[RUNTIME_GUARD][ABORT] 检测到数值异常 ({reason})，"
                f"但健康检查点不存在无法回滚: {latest_ckpt_path}"
            )
            print(msg)
            raise RuntimeGuardAbortError(msg)

        reload_fn(latest_ckpt_path)
        new_lrs: List[float] = []
        for opt in optimizers:
            for pg in opt.param_groups:
                pg["lr"] = float(pg["lr"]) * self.lr_decay
                new_lrs.append(float(pg["lr"]))

        record = {
            "rollback_idx": self.rollback_count,
            "reason": reason,
            "restored_from": str(latest_ckpt_path),
            "new_lrs": new_lrs,
        }
        self.events.append(record)
        print(
            f"[RUNTIME_GUARD][ROLLBACK {self.rollback_count}/{self.max_rollbacks}] "
            f"检测到数值异常: {reason} -> 已回滚至 {latest_ckpt_path.name}，学习率减半至 {new_lrs}"
        )
        return record


class DegeneracyMonitor:
    """退化诊断护栏：进度超 40% 后检测未完工或任一方 Wait/Hold/Idle > 85% 并打印 [DIAGNOSIS]。"""

    def __init__(
        self,
        progress_threshold: float = 0.40,
        wait_ratio_threshold: float = 0.85,
    ) -> None:
        self.progress_threshold = float(progress_threshold)
        self.wait_ratio_threshold = float(wait_ratio_threshold)
        self.diagnostics: List[Dict[str, Any]] = []

    def inspect(
        self,
        progress: float,
        episode: int,
        eval_summary: Dict[str, Any],
        entropy: Optional[float] = None,
    ) -> Optional[str]:
        """如实诊断策略退化并打印 [DIAGNOSIS]，绝不篡改超参或触发重跑。"""
        if float(progress) <= self.progress_threshold:
            return None

        comp = float(eval_summary.get("completion_rate", 1.0))
        pa_w = float(eval_summary.get("pa_wait_ratio", 0.0))
        ta_h = float(eval_summary.get("ta_hold_ratio", 0.0))
        aa_i = float(eval_summary.get("aa_idle_ratio", 0.0))

        reasons: List[str] = []
        if comp < 1.0 - 1e-9:
            reasons.append(f"completion_rate={comp * 100:.1f}%<100%")
        if pa_w > self.wait_ratio_threshold:
            reasons.append(f"PA_wait={pa_w * 100:.1f}%>{self.wait_ratio_threshold * 100:.0f}%")
        if ta_h > self.wait_ratio_threshold:
            reasons.append(f"TA_hold={ta_h * 100:.1f}%>{self.wait_ratio_threshold * 100:.0f}%")
        if aa_i > self.wait_ratio_threshold:
            reasons.append(f"AA_idle={aa_i * 100:.1f}%>{self.wait_ratio_threshold * 100:.0f}%")

        if not reasons:
            return None

        # 提取当前占比最高的 2 项异常费用辅助定位
        cost_items = [
            (k, float(eval_summary.get(f"cost_{k}", 0.0))) for k in COST_KEYS
        ]
        fail_pen = float(eval_summary.get("mean_trunc_fail_penalty", 0.0))
        if fail_pen > 0.0:
            cost_items.append(("fail_penalty", fail_pen))
        cost_items.sort(key=lambda x: x[1], reverse=True)
        top_costs = ", ".join(f"{k}={v:.1f}" for k, v in cost_items[:2])
        ent_str = f"{entropy:.4f}" if entropy is not None else "N/A"

        msg = (
            f"[DIAGNOSIS] ep={episode} (p={progress:.2f}) | "
            f"退化主体: {'; '.join(reasons)} | "
            f"异常费用项(Top-2): {top_costs} | 策略熵={ent_str}"
        )
        print(msg)
        self.diagnostics.append(
            {
                "episode": int(episode),
                "progress": float(progress),
                "reasons": reasons,
                "top_costs": cost_items[:2],
                "entropy": entropy,
                "message": msg,
            }
        )
        return msg


def assert_post_eval_gate(env: Any, info: Dict[str, Any]) -> None:
    """Post-Eval Gate 账本公平门禁：断言 alpha==0、soft_mask==False 且 7 项费用严格守恒。"""
    base_env = getattr(env, "unwrapped", env)
    alpha_val = float(getattr(base_env, "alpha", 0.0))
    soft_val = bool(getattr(base_env, "soft_mask_on", False))

    assert abs(alpha_val) < 1e-12, (
        f"[Post-Eval Gate] Eval 必须锁定 alpha == 0，实际 alpha={alpha_val}"
    )
    assert soft_val is False, (
        f"[Post-Eval Gate] Eval 必须锁定 soft_mask_on == False，实际={soft_val}"
    )

    bd = info["cost_breakdown"]
    total_cost = float(info["total_cost"])
    trunc_pen = float(info["trunc_fail_penalty"])
    assert np.isfinite(total_cost) and total_cost >= -1e-9, (
        f"[Post-Eval Gate] 非法 total_cost={total_cost}"
    )
    assert np.isfinite(trunc_pen) and trunc_pen >= -1e-9, (
        f"[Post-Eval Gate] 非法 trunc_fail_penalty={trunc_pen}"
    )

    item_sum = 0.0
    for k in COST_KEYS:
        val = float(bd[k])
        assert np.isfinite(val) and val >= -1e-9, (
            f"[Post-Eval Gate] 分项费用 cost_{k} 出现负值或 NaN/Inf: {val}"
        )
        item_sum += val

    ledger_err = abs((item_sum + trunc_pen) - total_cost)
    assert ledger_err < 1e-3, (
        f"[Post-Eval Gate] 7 项分项费用与总账不守恒: "
        f"sum(7项)+fail={item_sum + trunc_pen:.6f} vs TPC={total_cost:.6f} (err={ledger_err:.6f})"
    )
