"""统一 MARL 训练入口：支持注册中心全算法族、4 组消融自动命名、多规模混训与热启动微调。"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from algo.registry import create_trainer, list_algos
from config.env_config import EnvConfig, PROJECT_ROOT, RESULTS_DIR
from config.perturbation_schema import PerturbationConfig, load_perturbation_json
from config.scenario_schema import (
    ScenarioConfig,
    apply_scenario_cost_rates,
    load_scenario_json,
)
from config.train_config import (
    E_BENCHMARK,
    OFF_POLICY_UPE,
    OFF_POLICY_WARMUP_EPISODES,
    ON_POLICY_EPU,
    TrainConfig,
)
from env_wrappers.omw_aec_env import OMWAECEnv
from env_wrappers.stochastic_engine import make_omw_env


DEFAULT_SCENARIO_PATH: Path = PROJECT_ROOT / "configs" / "scenarios" / "base_26.json"


def parse_args() -> argparse.Namespace:
    """解析统一 MARL 训练命令行参数。"""
    available_algos = list_algos()
    parser = argparse.ArgumentParser(
        description="Unified MARL training entrypoint for OMW supply chain."
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="mappo",
        choices=available_algos,
        help=f"已注册 MARL 算法名（当前可用: {', '.join(available_algos)}）。",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=str(DEFAULT_SCENARIO_PATH),
        help="主算例 JSON 路径（单算例训练或混训主评测算例）。",
    )
    parser.add_argument(
        "--scenario-list",
        "--scenario_list",
        dest="scenario_list",
        type=str,
        nargs="+",
        default=None,
        help="多规模混训算例 JSON 路径列表（启用后自动开启 c_N=26/N 梯度缩放）。",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=E_BENCHMARK,
        help=f"总训练回合数（Gate-M 锁定基准 {E_BENCHMARK}）。",
    )
    parser.add_argument(
        "--rollout-episodes",
        type=int,
        default=ON_POLICY_EPU,
        help=f"On-Policy 每次更新采集回合数（Gate-M 锁定 {ON_POLICY_EPU}）。",
    )
    parser.add_argument(
        "--updates-per-episode",
        type=int,
        default=OFF_POLICY_UPE,
        help=f"Off-Policy 每回合梯度更新次数（Gate-M 锁定 {OFF_POLICY_UPE}）。",
    )
    parser.add_argument(
        "--warmup-episodes",
        type=int,
        default=OFF_POLICY_WARMUP_EPISODES,
        help=f"Off-Policy 随机预热回合数（默认 {OFF_POLICY_WARMUP_EPISODES}）。",
    )
    parser.add_argument("--ppo-epochs", type=int, default=5, help="PPO 更新 epoch 数。")
    parser.add_argument("--target-kl", type=float, default=0.02, help="KL 早停阈值。")
    parser.add_argument("--seed", type=int, default=0, help="单种子运行索引。")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="多种子列表（如 --seeds 0 1 2 3 4；设置后覆盖 --seed）。",
    )

    # 4 组核心模块消融开关
    parser.add_argument(
        "--no-pointer",
        action="store_true",
        help="消融 1：关闭 PA Pointer Head，退化为扁平 MLP Actor。",
    )
    parser.add_argument(
        "--no-popart",
        action="store_true",
        help="消融 2：关闭 Critic PopArt 价值归一化。",
    )
    parser.add_argument(
        "--pbrs-mode",
        type=str,
        default="anneal",
        choices=["anneal", "none", "fixed"],
        help="消融 3：PBRS 势能引导模式（anneal=40%-80% 退火 | none=全程 0 | fixed=恒定 alpha_init）。",
    )
    parser.add_argument(
        "--obs-mode",
        type=str,
        default="mode_b",
        choices=["mode_b", "mode_a"],
        help="消融 4：观测模式（mode_b=局部隔离 | mode_a=中间插入全局状态）。",
    )

    # 架构与优化超参
    parser.add_argument(
        "--critic-mode",
        type=str,
        default="multi_head",
        choices=["multi_head", "shared_onehot"],
        help="集中式 Critic 架构模式。",
    )
    parser.add_argument("--alpha-init", type=float, default=0.2, help="初始 PBRS 系数。")
    parser.add_argument("--lr-actor", type=float, default=3e-4, help="Actor 学习率。")
    parser.add_argument("--lr-critic", type=float, default=5e-4, help="Critic 学习率。")
    parser.add_argument("--eval-interval", type=int, default=32, help="定期评测间隔。")
    parser.add_argument("--eval-episodes", type=int, default=5, help="评测固定种子数。")
    parser.add_argument("--save-interval", type=int, default=64, help="latest.pt 保存间隔。")

    # 归档、微调与出图开关
    parser.add_argument(
        "--algo-name",
        type=str,
        default="",
        help="显式覆写归档算法名（留空时按 --algo 与消融开关自动派生）。",
    )
    parser.add_argument("--scenario-name", type=str, default="", help="覆写日志算例名。")
    parser.add_argument(
        "--results-dir",
        "--results_dir",
        dest="results_dir",
        type=str,
        default=str(RESULTS_DIR),
        help="结果输出根目录（冒烟测试请重定向至 results/_smoke_tmp）。",
    )
    parser.add_argument("--resume", type=str, default="", help="断点续训检查点路径。")
    parser.add_argument(
        "--pretrained-ckpt",
        "--pretrained_ckpt",
        dest="pretrained_ckpt",
        type=str,
        default="",
        help="预训练权重路径（传入后自动激活 finetune_mode=True）。",
    )
    parser.add_argument(
        "--perturbation",
        type=str,
        default="",
        help="正交随机扰动 JSON 路径（留空或 det.json 透传冻结原版 OMWEnv）。",
    )
    parser.add_argument(
        "--enable-transit-obs-ext",
        action="store_true",
        help="开启在途交通扩展观测特征（TA 8->11, AA 8->9, Critic 25->29 / 28->32）。",
    )
    parser.add_argument(
        "--crane-billing-mode",
        type=str,
        choices=["legacy", "s_curve"],
        default="s_curve",
        help="塔吊计费模式：s_curve（主线默认，高层固定共享塔吊 S 曲线断供归责）或 legacy（回归兼容）。",
    )
    parser.add_argument(
        "--c-starve",
        type=float,
        default=350.0,
        help="s_curve 模式下的塔吊断供综合窝工费率（元/h）。",
    )
    parser.add_argument(
        "--starve-buf-h",
        type=float,
        default=4.0,
        help="s_curve 模式下的基准进度 S 曲线允许缓冲时长（h）。",
    )
    parser.add_argument(
        "--train-pool-dir",
        type=str,
        default="",
        help="分布级训练算例池目录（加载目录下全部 .json 算例用于随机抽样训练）。",
    )
    parser.add_argument(
        "--val-dir",
        type=str,
        default="",
        help="独立验证集目录（用于挑选 best_tpc.pt，与测试集严格隔离）。",
    )
    parser.add_argument(
        "--s-curve-cache-dir",
        type=str,
        default="",
        help="S 曲线磁盘缓存目录（reset() 查表零开销）。",
    )
    parser.add_argument(
        "--scale-ref-cost",
        action="store_true",
        default=True,
        help="开启多规模尺度无关归一化与 c_ref(N)=10000*N/26 动态定标（默认开启）。",
    )
    parser.add_argument(
        "--no-scale-ref-cost",
        action="store_false",
        dest="scale_ref_cost",
        help="关闭多规模 c_ref(N) 动态定标。",
    )
    parser.add_argument(
        "--actor-arch",
        type=str,
        choices=["shared_scorer", "slot_attention", "mlp"],
        default="shared_scorer",
        help="PA Actor 网络架构（slot_attention 启用轻量 Cross-Attention）。",
    )
    parser.add_argument(
        "--enable-slot-dag-ext",
        action="store_true",
        help="开启 PA 候选槽位 4->7 维 DAG/模具倒计时扩展特征。",
    )
    parser.add_argument("--no-csv", action="store_true", help="终评跳过写入主表 CSV。")
    parser.add_argument("--auto-plot", action="store_true", help="终评后自动输出单跑诊断图。")
    parser.add_argument("--wandb", action="store_true", help="启用 W&B 日志。")
    return parser.parse_args()


def _build_train_config(
    args: argparse.Namespace,
    seed: int,
    resolved_scenario_name: str,
    use_scale_grad_norm: bool,
) -> TrainConfig:
    """根据命令行参数构建 TrainConfig 并自动派生清晰消融归档算法名。"""
    use_pointer = not bool(args.no_pointer)
    use_pbrs_annealing = args.pbrs_mode == "anneal"
    resolved_arch = "mlp" if not use_pointer else str(args.actor_arch)
    cfg = TrainConfig(
        actor_arch=resolved_arch,
        critic_mode=args.critic_mode,
        use_pointer_head=use_pointer,
        use_popart=not bool(args.no_popart),
        use_pbrs_annealing=use_pbrs_annealing,
        pbrs_mode=args.pbrs_mode,
        obs_mode=args.obs_mode,
        rollout_episodes=args.rollout_episodes,
        total_episodes=args.episodes,
        off_policy_updates_per_episode=args.updates_per_episode,
        off_policy_warmup_episodes=args.warmup_episodes,
        ppo_epochs=args.ppo_epochs,
        target_kl=args.target_kl,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        finetune_mode=bool(args.pretrained_ckpt),
        enable_transit_obs_ext=bool(args.enable_transit_obs_ext),
        use_scale_grad_norm=use_scale_grad_norm,
        seed=seed,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        save_interval=args.save_interval,
        algo_name=args.algo,
        scenario_name=resolved_scenario_name,
        use_wandb=bool(args.wandb),
    )
    derived_algo = (
        args.algo_name.strip()
        if args.algo_name.strip()
        else cfg.resolve_algo_name(args.algo)
    )
    cfg.algo_name = derived_algo
    cfg.run_name = f"{derived_algo}_{resolved_scenario_name}_s{seed}"
    return cfg


def _load_scenarios_from_dir(dir_path: str) -> List[ScenarioConfig]:
    """按文件名排序加载指定目录下的全部算例 JSON。"""
    p = Path(dir_path)
    if not p.is_dir():
        raise FileNotFoundError(f"Scenario directory not found: {p}")
    json_files = sorted(p.glob("*.json"))
    if not json_files:
        raise ValueError(f"No .json scenario files found in {p}")
    return [load_scenario_json(fp) for fp in json_files]


def run_single_seed(
    args: argparse.Namespace,
    seed: int,
    main_scenario: ScenarioConfig,
    scenario_list: Optional[List[ScenarioConfig]],
    val_scenarios: Optional[List[ScenarioConfig]] = None,
    perturbation: Optional[PerturbationConfig] = None,
) -> Dict[str, Any]:
    """实例化注册算法训练器并执行单随机种子端到端训练。"""
    resolved_scenario_name = args.scenario_name or main_scenario.name
    env_cfg = apply_scenario_cost_rates(
        EnvConfig(
            alpha_init=args.alpha_init,
            crane_billing_mode=args.crane_billing_mode,
            c_starve=float(args.c_starve),
            starve_buf_h=float(args.starve_buf_h),
            scale_ref_cost=bool(args.scale_ref_cost),
            enable_slot_dag_ext=bool(args.enable_slot_dag_ext),
        ),
        main_scenario,
    )
    train_cfg = _build_train_config(
        args=args,
        seed=seed,
        resolved_scenario_name=resolved_scenario_name,
        use_scale_grad_norm=bool(scenario_list and len(scenario_list) > 1),
    )

    # 通过 make_omw_env + OMWAECEnv 动态探测精确 obs_spec（含可选在途扩展维度）
    cache_dir = Path(args.s_curve_cache_dir) if args.s_curve_cache_dir else None
    raw_probe = make_omw_env(
        scenario=main_scenario,
        cfg=env_cfg,
        perturbation=perturbation,
        enable_transit_obs_ext=bool(train_cfg.enable_transit_obs_ext),
        s_curve_cache_dir=cache_dir,
    )
    probe_env = OMWAECEnv(base_env=raw_probe, obs_mode=train_cfg.obs_mode)
    trainer = create_trainer(
        name=args.algo,
        env_cfg=env_cfg,
        train_cfg=train_cfg,
        obs_spec=probe_env.obs_spec,
    )
    return trainer.fit(
        scenario=main_scenario,
        scenario_list=scenario_list,
        val_scenarios=val_scenarios,
        s_curve_cache_dir=cache_dir,
        results_dir=Path(args.results_dir),
        resume_ckpt=args.resume,
        pretrained_ckpt=args.pretrained_ckpt,
        write_csv=not bool(args.no_csv),
        auto_plot=bool(args.auto_plot),
        perturbation=perturbation,
    )


def main() -> None:
    """统一 MARL 多随机种子训练主入口。"""
    args = parse_args()
    main_scenario = load_scenario_json(args.scenario)
    perturbation: Optional[PerturbationConfig] = (
        load_perturbation_json(args.perturbation) if args.perturbation else None
    )
    if args.train_pool_dir:
        scenario_list = _load_scenarios_from_dir(args.train_pool_dir)
    elif args.scenario_list:
        scenario_list = [load_scenario_json(p) for p in args.scenario_list]
    else:
        scenario_list = None
    val_scenarios: Optional[List[ScenarioConfig]] = (
        _load_scenarios_from_dir(args.val_dir) if args.val_dir else None
    )
    seed_list: List[int] = (
        [int(s) for s in args.seeds] if args.seeds is not None else [int(args.seed)]
    )

    results: List[Dict[str, Any]] = []
    for s in seed_list:
        results.append(
            run_single_seed(
                args,
                s,
                main_scenario,
                scenario_list,
                val_scenarios=val_scenarios,
                perturbation=perturbation,
            )
        )

    tpcs = [r["tpc"] for r in results]
    comps = [r["completion_rate"] for r in results]
    algo_label = results[0]["algo_name"] if results else args.algo

    best_rule_str = ""
    br_cfg = PROJECT_ROOT / "configs" / "best_rule_config.json"
    if br_cfg.exists() and main_scenario.name == "base_26":
        with br_cfg.open("r", encoding="utf-8") as f:
            br = json.load(f)
        br_tpc = float(br.get("tpc", float("nan")))
        if np.isfinite(br_tpc):
            best_rule_str = (
                f" | Best-Rule={br_tpc:.2f} "
                f"(beats_best_rule={float(np.mean(tpcs)) < br_tpc})"
            )

    print(
        f"[MARL Summary] algo={algo_label} | scenario={main_scenario.name} | "
        f"seeds={seed_list} | TPC={float(np.mean(tpcs)):.2f} +/- {float(np.std(tpcs)):.2f} | "
        f"min_Comp={min(comps) * 100:.1f}%{best_rule_str}"
    )


if __name__ == "__main__":
    main()
