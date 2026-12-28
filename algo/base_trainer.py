"""通用 MARL 训练器抽象底座：统一多算例混训、finetune_mode、双轨权重、三道护栏与终评唯一主表落盘。"""

from abc import ABC, abstractmethod
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from agents.base_policy import BasePolicy
from config.env_config import (
    EnvConfig,
    RESULTS_DIR,
    create_run_dir,
    save_config_snapshot,
)
from config.scenario_schema import ScenarioConfig, apply_scenario_cost_rates
from config.train_config import TrainConfig
from env_wrappers.joint_cache_wrapper import JointActionCacheWrapper
from env_wrappers.omw_aec_env import OMWAECEnv
from eval_runner import evaluate_policy, export_deterministic_trace
from utils.logger import BenchmarkLogger
from utils.runtime_guard import DegeneracyMonitor, RuntimeGuard


def set_global_seeds(seed: int) -> None:
    """统一设置 Python、NumPy 与 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    """解析 PyTorch 运行设备（无可用 CUDA 时自动回退 CPU）。"""
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


class BaseMARLTrainer(ABC):
    """跨流派 MARL 训练器统一抽象底座（On-Policy / Off-Policy / Risk-Sensitive 共用）。"""

    requires_joint_cache: bool = False

    def __init__(
        self,
        policy: BasePolicy,
        train_cfg: TrainConfig,
        env_cfg: EnvConfig,
        obs_spec: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.policy = policy
        self.train_cfg = train_cfg
        self.env_cfg = env_cfg
        self.obs_spec = obs_spec
        self.device: torch.device = getattr(
            policy, "device", resolve_device(train_cfg.device)
        )
        self.last_health_error: str = ""
        self.current_scale_grad_factor: float = 1.0

    # ------------------------------------------------------------------
    # 子类必须实现的 6 个最小算法契约方法
    # ------------------------------------------------------------------
    @abstractmethod
    def collect_rollout(
        self,
        env: Any,
        num_episodes: int,
        start_episode: int,
        total_episodes: int,
        base_seed: int,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """采集指定数量完整回合的异步交互数据，返回标量统计指标字典。"""

    @abstractmethod
    def update(
        self, runtime_guard: Optional[RuntimeGuard] = None
    ) -> Dict[str, float]:
        """执行一次策略/价值更新并做更新前健康校验，返回纯有限浮点指标字典。"""

    @abstractmethod
    def get_optimizers(self) -> List[torch.optim.Optimizer]:
        """返回参与训练的所有优化器列表，供 RuntimeGuard 回滚时学习率减半。"""

    @abstractmethod
    def get_named_modules(self) -> Dict[str, nn.Module]:
        """返回命名网络模块字典，供 RuntimeGuard 精确定位 NaN/Inf 病变参数。"""

    @abstractmethod
    def save_checkpoint(
        self,
        path: Union[str, Path],
        episode: int,
        progress: float,
        best_eval_tpc: float,
        update_iter: int = 0,
        **extra_meta: Any,
    ) -> None:
        """保存完整训练检查点（含网络参数、PopArt 统计量、优化器与 RNG 状态）。"""

    @abstractmethod
    def load_checkpoint(
        self,
        path: Union[str, Path],
        restore_rng: bool = True,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """从检查点恢复训练状态并返回元信息字典（episode / update_iter / best_eval_tpc）。"""

    # ------------------------------------------------------------------
    # 可覆写钩子：评测策略导出与热启动加载
    # ------------------------------------------------------------------
    def get_eval_policy(self) -> BasePolicy:
        """返回用于确定性评测的推理策略对象（默认直接返回 self.policy）。"""
        return self.policy

    def get_episodes_per_update(self) -> int:
        """返回每次迭代采集的完整回合数（On-Policy 用 rollout_episodes，Off-Policy 子类可覆写为 1）。"""
        return max(1, int(self.train_cfg.rollout_episodes))

    def load_pretrained(self, path: Union[str, Path]) -> Dict[str, Any]:
        """加载预训练权重并激活 finetune_mode（保留 PopArt 统计量、不恢复旧优化器与 RNG）。"""
        self.train_cfg.finetune_mode = True
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        if hasattr(self.policy, "load_state_dict"):
            self.policy.load_state_dict(payload)
        return {
            "pretrained_from": str(path),
            "source_episode": int(payload.get("episode", 0)),
            "source_best_eval_tpc": float(payload.get("best_eval_tpc", float("inf"))),
        }

    # ------------------------------------------------------------------
    # 公共配置、环境组装与梯度定标工具
    # ------------------------------------------------------------------
    def resolve_episode_env_cfg(
        self, base_env_cfg: EnvConfig, scenario: ScenarioConfig
    ) -> EnvConfig:
        """注入算例费率并按 finetune_mode / PBRS 消融开关生成当次训练生效的 EnvConfig。"""
        cfg = apply_scenario_cost_rates(base_env_cfg, scenario)
        if self.train_cfg.finetune_mode:
            # 微调模式锁死退火：全程无软掩码、无势能引导，防反噬预训练表征
            return replace(
                cfg,
                alpha_init=0.0,
                enable_mask_annealing=False,
                soft_mask_anneal_end=0.0,
            )

        if not self.train_cfg.use_pbrs_annealing:
            if self.train_cfg.pbrs_mode == "none":
                return replace(cfg, alpha_init=0.0)
            if self.train_cfg.pbrs_mode == "fixed":
                # alpha_anneal_start == alpha_anneal_end == 2.0 确保 progress<=1.0 恒返回 alpha_init
                return replace(cfg, alpha_anneal_start=2.0, alpha_anneal_end=2.0)
        return cfg

    def compute_scale_grad_factor(self, scenario: ScenarioConfig) -> float:
        """计算多规模混训的训练梯度缩放因子 c_N = 26 / N（评测阶段严禁使用）。"""
        if not self.train_cfg.use_scale_grad_norm:
            return 1.0
        return float(self.train_cfg.scale_grad_norm_base_n) / float(
            max(1, int(scenario.n_items))
        )

    def build_env(
        self,
        scenario: ScenarioConfig,
        env_cfg: EnvConfig,
        perturbation: Any = None,
        s_curve_cache_dir: Optional[Union[str, Path]] = None,
    ) -> Any:
        """通过 make_omw_env 组装底层环境（支持 s_curve/随机扰动）并外包 OMWAECEnv。"""
        from env_wrappers.stochastic_engine import make_omw_env

        raw_env = make_omw_env(
            scenario=scenario,
            cfg=env_cfg,
            perturbation=perturbation,
            enable_transit_obs_ext=bool(self.train_cfg.enable_transit_obs_ext),
            s_curve_cache_dir=s_curve_cache_dir,
        )
        base_env = OMWAECEnv(
            base_env=raw_env,
            obs_mode=self.train_cfg.obs_mode,
            sync_scenario_cfg=False,
        )
        if self.requires_joint_cache:
            return JointActionCacheWrapper(base_env)
        return base_env

    # ------------------------------------------------------------------
    # 统一端到端训练闭环：单算例/多算例混训 + 三道护栏 + 终评唯一主表落盘
    # ------------------------------------------------------------------
    def fit(
        self,
        scenario: ScenarioConfig,
        scenario_list: Optional[Sequence[ScenarioConfig]] = None,
        val_scenarios: Optional[Sequence[ScenarioConfig]] = None,
        s_curve_cache_dir: Optional[Union[str, Path]] = None,
        results_dir: Union[str, Path] = RESULTS_DIR,
        resume_ckpt: str = "",
        pretrained_ckpt: str = "",
        write_csv: bool = True,
        auto_plot: bool = False,
        perturbation: Any = None,
    ) -> Dict[str, Any]:
        """执行完整 MARL 训练、三道护栏体检、双轨检查点维护与终评唯一主表落盘。"""
        set_global_seeds(int(self.train_cfg.seed))
        train_scenarios: List[ScenarioConfig] = (
            list(scenario_list) if scenario_list else [scenario]
        )
        if len(train_scenarios) > 1:
            self.train_cfg.use_scale_grad_norm = True

        # 传入预训练权重时自动激活微调模式，防退火反噬
        if pretrained_ckpt:
            self.train_cfg.finetune_mode = True

        resolved_results_dir = Path(results_dir)
        run_paths = create_run_dir(
            algo_name=self.train_cfg.algo_name, results_dir=resolved_results_dir
        )
        start_time_iso = datetime.now().isoformat(timespec="seconds")

        eval_env_cfg = apply_scenario_cost_rates(self.env_cfg, scenario)
        train_env_pool: List[Tuple[ScenarioConfig, Any, float]] = []
        for sc in train_scenarios:
            sc_env_cfg = self.resolve_episode_env_cfg(self.env_cfg, sc)
            sc_env = self.build_env(
                sc, sc_env_cfg, perturbation=perturbation, s_curve_cache_dir=s_curve_cache_dir
            )
            grad_factor = self.compute_scale_grad_factor(sc)
            train_env_pool.append((sc, sc_env, grad_factor))

        extra_snap: Dict[str, Any] = {
            "train_scenarios_count": len(train_scenarios),
            "val_scenarios_count": len(val_scenarios) if val_scenarios else 0,
            "finetune_mode": bool(self.train_cfg.finetune_mode),
        }
        if resume_ckpt:
            extra_snap["resumed_from"] = resume_ckpt
        if pretrained_ckpt:
            extra_snap["pretrained_from"] = pretrained_ckpt

        save_config_snapshot(
            run_paths=run_paths,
            algo_name=self.train_cfg.algo_name,
            scenario_name=self.train_cfg.scenario_name,
            seed=self.train_cfg.seed,
            start_time=start_time_iso,
            train_cfg=self.train_cfg,
            env_cfg=eval_env_cfg,
            scenario=scenario,
            extra=extra_snap,
        )

        runtime_guard = RuntimeGuard(max_rollbacks=3, lr_decay=0.5)
        degeneracy_monitor = DegeneracyMonitor(
            progress_threshold=0.40, wait_ratio_threshold=0.85
        )
        logger = BenchmarkLogger(
            run_name=self.train_cfg.run_name,
            log_dir=run_paths.logs_dir,
            use_wandb=self.train_cfg.use_wandb,
            wandb_project=self.train_cfg.wandb_project,
            wandb_config={
                **asdict(self.train_cfg),
                "alpha_init": self.env_cfg.alpha_init,
            },
        )

        start_episode = 0
        update_iter = 0
        best_eval_tpc = float("inf")

        if pretrained_ckpt:
            pre_meta = self.load_pretrained(pretrained_ckpt)
            print(
                f"[Train] Loaded pretrained weights from {pretrained_ckpt} "
                f"(finetune_mode=True, source_tpc={pre_meta.get('source_best_eval_tpc', float('inf')):.2f})"
            )
        elif resume_ckpt:
            meta = self.load_checkpoint(resume_ckpt, restore_rng=True)
            start_episode = int(meta.get("episode", 0))
            update_iter = int(meta.get("update_iter", 0))
            best_eval_tpc = float(meta.get("best_eval_tpc", float("inf")))
            print(
                f"[Train] Resumed from {resume_ckpt} at ep={start_episode}, "
                f"update_iter={update_iter}, best_eval_tpc={best_eval_tpc:.2f}"
            )

        best_ckpt = run_paths.checkpoints_dir / "best_tpc.pt"
        latest_ckpt = run_paths.checkpoints_dir / "latest.pt"
        best_trace_path = run_paths.logs_dir / "best_trace.json"
        eval_seeds = [
            self.train_cfg.eval_seed_start + i
            for i in range(self.train_cfg.eval_episodes)
        ]

        # 预先落盘初始健康 latest.pt，确保首次更新遇 NaN/Inf 亦有安全回滚点
        self.save_checkpoint(
            latest_ckpt,
            episode=start_episode,
            progress=min(
                1.0, float(start_episode) / float(max(1, self.train_cfg.total_episodes))
            ),
            best_eval_tpc=best_eval_tpc,
            update_iter=update_iter,
            algo_name=self.train_cfg.algo_name,
            scenario_name=self.train_cfg.scenario_name,
            run_timestamp=run_paths.run_timestamp,
            seed=self.train_cfg.seed,
        )

        print(
            f"[Train] Starting {self.train_cfg.algo_name}: scenario={self.train_cfg.scenario_name} "
            f"(N={scenario.n_items}, pool={len(train_env_pool)}), run_dir={run_paths.run_dir}, "
            f"device={self.device}, episodes={start_episode}->{self.train_cfg.total_episodes}, "
            f"obs_mode={self.train_cfg.obs_mode}, finetune={self.train_cfg.finetune_mode}"
        )

        t0 = time.perf_counter()
        ep = start_episode
        batch_size_eps = self.get_episodes_per_update()
        pool_idx = 0

        while ep < self.train_cfg.total_episodes:
            batch_eps = min(batch_size_eps, self.train_cfg.total_episodes - ep)
            _, active_env, grad_factor = train_env_pool[pool_idx % len(train_env_pool)]
            pool_idx += 1
            self.current_scale_grad_factor = grad_factor

            rollout_stats = self.collect_rollout(
                env=active_env,
                num_episodes=batch_eps,
                start_episode=ep,
                total_episodes=self.train_cfg.total_episodes,
                base_seed=self.train_cfg.seed,
            )
            train_stats = self.update(runtime_guard=runtime_guard)
            if float(train_stats.get("health_ok", 1.0)) < 0.5:
                runtime_guard.trigger_rollback(
                    reason=self.last_health_error or "non-finite update",
                    latest_ckpt_path=latest_ckpt,
                    reload_fn=lambda p: self.load_checkpoint(p, restore_rng=False),
                    optimizers=self.get_optimizers(),
                )
                continue

            update_iter += 1
            ep += batch_eps
            progress = min(
                1.0, float(ep) / float(max(1, self.train_cfg.total_episodes))
            )
            elapsed = time.perf_counter() - t0
            logger.log_train(
                step=ep,
                metrics={
                    **rollout_stats,
                    **train_stats,
                    "progress": progress,
                    "elapsed_s": elapsed,
                },
            )

            print(
                f"[{self.train_cfg.algo_name} Ep {ep:4d}/{self.train_cfg.total_episodes}] "
                f"TPC={rollout_stats.get('rollout_mean_tpc', 0.0):.0f} | "
                f"Comp={rollout_stats.get('rollout_completion_rate', 0.0) * 100:.0f}% | "
                f"PLoss={train_stats.get('policy_loss', 0.0):.4f} | "
                f"VLoss={train_stats.get('value_loss', 0.0):.4f} | "
                f"Ent={train_stats.get('entropy', 0.0):.3f} | "
                f"alpha={rollout_stats.get('alpha', 0.0):.3f}"
            )

            should_eval = (ep % self.train_cfg.eval_interval == 0) or (
                ep >= self.train_cfg.total_episodes
            )
            eval_tpc_val: object = ""
            eval_makespan_val: object = ""
            eval_comp_val: object = ""
            if should_eval:
                # 若提供独立验证集 val_scenarios，则在全部 Val 算例上聚合评测并选模（零测试集泄露）
                if val_scenarios:
                    val_tpcs, val_ms, val_comps = [], [], []
                    for v_idx, v_sc in enumerate(val_scenarios):
                        v_cfg = apply_scenario_cost_rates(self.env_cfg, v_sc)
                        v_res = evaluate_policy(
                            policy=self.get_eval_policy(),
                            scenario=v_sc,
                            env_cfg=v_cfg,
                            seeds=[self.train_cfg.eval_seed_start + v_idx],
                            policy_name=f"{self.train_cfg.algo_name}_val_ep{ep}",
                            scenario_name=v_sc.name,
                            checkpoint_path=str(best_ckpt),
                            logger=logger,
                            write_csv=False,
                            algo_name=self.train_cfg.algo_name,
                            eval_mode="val_eval",
                            run_dir=str(run_paths.run_dir),
                            results_dir=resolved_results_dir,
                            obs_mode=self.train_cfg.obs_mode,
                            perturbation=perturbation,
                            enable_transit_obs_ext=bool(self.train_cfg.enable_transit_obs_ext),
                        )
                        val_tpcs.append(float(v_res["mean_tpc"]))
                        val_ms.append(float(v_res["mean_makespan_h"]))
                        val_comps.append(float(v_res["completion_rate"]))
                    eval_summary = {
                        "mean_tpc": float(np.mean(val_tpcs)),
                        "mean_makespan_h": float(np.mean(val_ms)),
                        "completion_rate": float(np.mean(val_comps)),
                        "pa_wait_ratio": 0.0,
                        "ta_hold_ratio": 0.0,
                        "aa_idle_ratio": 0.0,
                    }
                else:
                    # 中间定期评测强制 write_csv=False，绝不污染正式 benchmark_raw.csv
                    eval_summary = evaluate_policy(
                        policy=self.get_eval_policy(),
                        scenario=scenario,
                        env_cfg=eval_env_cfg,
                        seeds=eval_seeds,
                        policy_name=f"{self.train_cfg.algo_name}_ep{ep}",
                        scenario_name=self.train_cfg.scenario_name,
                        checkpoint_path=str(best_ckpt),
                        logger=logger,
                        write_csv=False,
                        algo_name=self.train_cfg.algo_name,
                        eval_mode="train_eval",
                        run_dir=str(run_paths.run_dir),
                        results_dir=resolved_results_dir,
                        obs_mode=self.train_cfg.obs_mode,
                        perturbation=perturbation,
                        enable_transit_obs_ext=bool(self.train_cfg.enable_transit_obs_ext),
                    )
                degeneracy_monitor.inspect(
                    progress=progress,
                    episode=ep,
                    eval_summary=eval_summary,
                    entropy=float(train_stats.get("entropy", 0.0)),
                )
                eval_tpc_val = eval_summary["mean_tpc"]
                eval_makespan_val = eval_summary["mean_makespan_h"]
                eval_comp_val = eval_summary["completion_rate"]
                logger.log_train(
                    step=ep,
                    metrics={
                        "eval_mean_tpc": eval_summary["mean_tpc"],
                        "eval_completion_rate": eval_summary["completion_rate"],
                        "eval_makespan_h": eval_summary["mean_makespan_h"],
                    },
                )

                is_better = (
                    eval_summary["completion_rate"] >= 1.0
                    and eval_summary["mean_tpc"] < best_eval_tpc
                )
                if is_better or (
                    best_eval_tpc == float("inf")
                    and eval_summary["completion_rate"] > 0.0
                ):
                    best_eval_tpc = float(eval_summary["mean_tpc"])
                    self.save_checkpoint(
                        best_ckpt,
                        episode=ep,
                        progress=progress,
                        best_eval_tpc=best_eval_tpc,
                        update_iter=update_iter,
                        algo_name=self.train_cfg.algo_name,
                        scenario_name=self.train_cfg.scenario_name,
                        run_timestamp=run_paths.run_timestamp,
                        seed=self.train_cfg.seed,
                    )
                    export_deterministic_trace(
                        policy=self.get_eval_policy(),
                        scenario=scenario,
                        env_cfg=eval_env_cfg,
                        seed=eval_seeds[0],
                        out_path=best_trace_path,
                        obs_mode=self.train_cfg.obs_mode,
                        perturbation=perturbation,
                        enable_transit_obs_ext=bool(
                            self.train_cfg.enable_transit_obs_ext
                        ),
                        metadata={
                            "algo_name": self.train_cfg.algo_name,
                            "scenario_name": self.train_cfg.scenario_name,
                            "update_iter": update_iter,
                            "episode": ep,
                            "eval_mean_tpc": best_eval_tpc,
                        },
                    )
                    print(
                        f"[Train] New best checkpoint -> {best_ckpt} "
                        f"(TPC={best_eval_tpc:.2f}), trace -> {best_trace_path}"
                    )

            logger.log_train_metrics(
                {
                    "update_iter": update_iter,
                    "total_episodes": ep,
                    "progress": progress,
                    "alpha": rollout_stats.get("alpha", 0.0),
                    "soft_mask_on": int(bool(rollout_stats.get("soft_mask_on", 0))),
                    "mean_ep_return": rollout_stats.get("mean_ep_return", 0.0),
                    "eval_tpc": eval_tpc_val,
                    "eval_makespan": eval_makespan_val,
                    "eval_completion_rate": eval_comp_val,
                    "pa_actor_loss": train_stats.get("pa_actor_loss", 0.0),
                    "ta_actor_loss": train_stats.get("ta_actor_loss", 0.0),
                    "aa_actor_loss": train_stats.get("aa_actor_loss", 0.0),
                    "critic_loss": train_stats.get("critic_loss", 0.0),
                    "entropy": train_stats.get("entropy", 0.0),
                    "approx_kl": train_stats.get("approx_kl", 0.0),
                    "pa_wait_ratio": rollout_stats.get("pa_wait_ratio", 0.0),
                    "ta_hold_ratio": rollout_stats.get("ta_hold_ratio", 0.0),
                    "aa_idle_ratio": rollout_stats.get("aa_idle_ratio", 0.0),
                }
            )

            if (ep % self.train_cfg.save_interval == 0) or (
                ep >= self.train_cfg.total_episodes
            ):
                self.save_checkpoint(
                    latest_ckpt,
                    episode=ep,
                    progress=progress,
                    best_eval_tpc=best_eval_tpc,
                    update_iter=update_iter,
                    algo_name=self.train_cfg.algo_name,
                    scenario_name=self.train_cfg.scenario_name,
                    run_timestamp=run_paths.run_timestamp,
                    seed=self.train_cfg.seed,
                )

        # 训练结束仅对最优权重 best_tpc.pt（若不存在回退 latest.pt）执行 1 次正式终评并落盘主表
        final_ckpt = best_ckpt if best_ckpt.exists() else latest_ckpt
        self.load_checkpoint(final_ckpt, restore_rng=False)
        final_summary = evaluate_policy(
            policy=self.get_eval_policy(),
            scenario=scenario,
            env_cfg=eval_env_cfg,
            seeds=eval_seeds,
            policy_name=f"{self.train_cfg.algo_name}_best_s{self.train_cfg.seed}",
            scenario_name=self.train_cfg.scenario_name,
            checkpoint_path=str(final_ckpt),
            logger=logger,
            write_csv=write_csv,
            algo_name=self.train_cfg.algo_name,
            eval_mode="final_best_eval",
            run_dir=str(run_paths.run_dir),
            results_dir=resolved_results_dir,
            obs_mode=self.train_cfg.obs_mode,
            perturbation=perturbation,
            enable_transit_obs_ext=bool(self.train_cfg.enable_transit_obs_ext),
            model_seed=self.train_cfg.seed,
        )

        logger.close()
        if auto_plot:
            from utils.plotter import plot_run_figures

            plot_run_figures(run_paths.run_dir)

        print(
            f"[Train] {self.train_cfg.algo_name} seed={self.train_cfg.seed} finished in "
            f"{time.perf_counter() - t0:.1f}s | TPC={final_summary['mean_tpc']:.2f} | "
            f"Comp={final_summary['completion_rate'] * 100:.1f}% | "
            f"Rollbacks={runtime_guard.rollback_count}"
        )
        return {
            "algo_name": self.train_cfg.algo_name,
            "seed": int(self.train_cfg.seed),
            "run_dir": str(run_paths.run_dir),
            "best_ckpt": str(final_ckpt),
            "tpc": float(final_summary["mean_tpc"]),
            "completion_rate": float(final_summary["completion_rate"]),
            "makespan": float(final_summary["mean_makespan_h"]),
            "pa_wait_ratio": float(final_summary["pa_wait_ratio"]),
            "ta_hold_ratio": float(final_summary["ta_hold_ratio"]),
            "aa_idle_ratio": float(final_summary["aa_idle_ratio"]),
            "rollbacks": int(runtime_guard.rollback_count),
        }
