"""Phase 4 多规模双轨（Zero-Shot + 混训微调）× 双工况（det + severe CRN）泛化压测脚本。"""

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.alns_solver import ALNSSolver
from agents.memetic_ga import MemeticGASolver
from agents.rule_baselines import build_naive_fifo_policy, screen_rule_combinations
from algo.registry import create_trainer, list_algos, load_policy
from config.env_config import EnvConfig, PROJECT_ROOT, RESULTS_DIR
from config.perturbation_schema import PerturbationConfig, load_perturbation_json
from config.scenario_schema import (
    ScenarioConfig,
    apply_scenario_cost_rates,
    load_scenario_json,
    save_scenario_json,
)
from config.train_config import TrainConfig
from env_wrappers.omw_aec_env import OMWAECEnv
from env_wrappers.stochastic_engine import make_omw_env
from eval_runner import evaluate_policy
from utils.scenario_generator import generate_parametric_scenario


SCENARIOS_DIR: Path = PROJECT_ROOT / "configs" / "scenarios"
PERTURBATIONS_DIR: Path = PROJECT_ROOT / "configs" / "perturbations"
DEFAULT_TARGET_SCALES: Tuple[int, ...] = (30, 60, 120, 180)


def ensure_multiscale_scenarios(
    target_scales: Sequence[int] = DEFAULT_TARGET_SCALES,
    seed: int = 42,
    scenarios_dir: Path = SCENARIOS_DIR,
) -> List[Path]:
    """确保 base_26 与约 30/60/120/180 块（按标准层自然浮动命名 scale_{N}.json）全部就绪。"""
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    resolved: List[Path] = []

    base_26 = scenarios_dir / "base_26.json"
    if not base_26.exists():
        raise FileNotFoundError(
            f"缺少基准算例 {base_26}，请先运行 python -m utils.scenario_generator --init_defaults"
        )
    resolved.append(base_26)

    for target_n in target_scales:
        # 若目录中已存在对应量级（允许 ±9 块个位数自然浮动）的 scale_{N}.json 则直接复用
        existing_match: Optional[Path] = None
        for p in sorted(scenarios_dir.glob("scale_*.json")):
            try:
                n_val = int(p.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            if abs(n_val - int(target_n)) <= 9:
                existing_match = p
                break

        if existing_match is not None:
            resolved.append(existing_match)
            continue

        sc = generate_parametric_scenario(
            target_n_items=int(target_n),
            name=None,
            seed=int(seed) + int(target_n),
            exact_n=False,
        )
        out_path = scenarios_dir / f"{sc.name}.json"
        save_scenario_json(sc, out_path)
        print(
            f"[Multiscale] Generated {out_path.name}: N={sc.n_items}, "
            f"packing={sc.packing_mode}, t_deadline={sc.t_deadline:.1f}h"
        )
        resolved.append(out_path)

    return resolved


def _eval_dual_regime(
    policy: Any,
    algo_name: str,
    scenario: ScenarioConfig,
    env_cfg: EnvConfig,
    det_pert: PerturbationConfig,
    sev_pert: PerturbationConfig,
    mc_episodes: int,
    out_dir: Path,
    obs_mode: str = "mode_b",
    enable_transit_obs_ext: bool = False,
    model_seed: Any = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """在同一算例上同步执行确定性（det）与重度随机（severe CRN）双工况评测。"""
    det_res = evaluate_policy(
        policy=policy,
        scenario=scenario,
        env_cfg=env_cfg,
        seeds=[0],
        policy_name=f"{algo_name}_det",
        scenario_name=scenario.name,
        write_csv=True,
        algo_name=algo_name,
        eval_mode="multiscale_det",
        results_dir=out_dir,
        obs_mode=obs_mode,
        perturbation=det_pert,
        enable_transit_obs_ext=enable_transit_obs_ext,
        model_seed=model_seed,
        write_mc_csv=False,
    )
    mc_seeds = [1000 + i for i in range(max(1, int(mc_episodes)))]
    sev_res = evaluate_policy(
        policy=policy,
        scenario=scenario,
        env_cfg=env_cfg,
        seeds=mc_seeds,
        policy_name=f"{algo_name}_severe",
        scenario_name=scenario.name,
        write_csv=True,
        algo_name=algo_name,
        eval_mode="multiscale_severe_crn",
        results_dir=out_dir,
        obs_mode=obs_mode,
        perturbation=sev_pert,
        enable_transit_obs_ext=enable_transit_obs_ext,
        model_seed=model_seed,
        write_mc_csv=True,
    )
    return det_res, sev_res


def parse_args() -> argparse.Namespace:
    available_algos = list_algos()
    parser = argparse.ArgumentParser(
        description="Phase 4 multi-scale (26/~30/~60/~120/~180) dual-track & dual-regime benchmark."
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=list(DEFAULT_TARGET_SCALES),
        help="目标多规模量级列表（默认 30 60 120 180，连同 base_26 构成 5 档）。",
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="mappo",
        choices=available_algos,
        help="用于 Zero-Shot 与混训微调的 MARL 主底座算法。",
    )
    parser.add_argument(
        "--pretrained-ckpt",
        "--pretrained_ckpt",
        dest="pretrained_ckpt",
        type=str,
        default="",
        help="26 块预训练 best_tpc.pt 路径（提供后在各规模上直接执行 Zero-Shot 与可选微调）。",
    )
    parser.add_argument(
        "--run-finetune",
        action="store_true",
        help="执行多规模混训微调轨道（启用梯度定标 c_N=26/N 与 finetune_mode）。",
    )
    parser.add_argument(
        "--finetune-episodes",
        type=int,
        default=320,
        help="多规模混训微调回合数。",
    )
    parser.add_argument(
        "--include-meta",
        action="store_true",
        help="在各规模纳入限时 Memetic GA 与 ALNS 同场对比。",
    )
    parser.add_argument(
        "--meta-time-limit",
        type=float,
        default=180.0,
        help="元启发式单规模搜索时间上限（秒）。",
    )
    parser.add_argument(
        "--mc-episodes",
        type=int,
        default=50,
        help="重度随机工况 CRN 评测局数（正式 50，--smoke 自动降至 3）。",
    )
    parser.add_argument(
        "--enable-transit-obs-ext",
        action="store_true",
        help="评测与微调启用在途扩展观测特征。",
    )
    parser.add_argument(
        "--obs-mode",
        type=str,
        default="mode_b",
        choices=["mode_b", "mode_a"],
        help="MARL 观测模式。",
    )
    parser.add_argument(
        "--out-dir",
        "--out_dir",
        dest="out_dir",
        type=str,
        default=str(RESULTS_DIR / "multiscale_bench"),
        help="压测结果输出目录（冒烟模式请指向 results/_smoke_tmp）。",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="极速冒烟模式：校验全 5 档算例生成与双轨双工况端到端闭环（不污染主表）。",
    )
    parser.add_argument(
        "--auto-plot",
        action="store_true",
        help="压测结束后自动调用 plotter 生成第 12/13 号等横向对比图。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario_paths = ensure_multiscale_scenarios(target_scales=args.scales)
    scenarios = [load_scenario_json(p) for p in scenario_paths]
    det_pert = load_perturbation_json(PERTURBATIONS_DIR / "det.json")
    sev_pert = load_perturbation_json(PERTURBATIONS_DIR / "full_stochastic_severe.json")

    mc_eps = 3 if args.smoke else int(args.mc_episodes)
    print(
        f"[Multiscale] Loaded {len(scenarios)} scales: "
        f"{[(s.name, s.n_items) for s in scenarios]} | mc_episodes={mc_eps} | out_dir={out_dir}"
    )

    # 1. 规则标尺（Best-Rule 36 组按规模预筛 + Naive-FIFO）覆盖全 5 档双工况
    for sc in scenarios:
        env_cfg = apply_scenario_cost_rates(EnvConfig(), sc)
        best_rule_pol, _ = screen_rule_combinations(
            scenario=sc,
            env_cfg=env_cfg,
            eval_seed=0,
            out_csv=out_dir / f"rule_grid_{sc.name}.csv",
            best_config_path=out_dir / f"best_rule_{sc.name}.json",
        )
        _eval_dual_regime(
            policy=best_rule_pol,
            algo_name="best_rule",
            scenario=sc,
            env_cfg=env_cfg,
            det_pert=det_pert,
            sev_pert=sev_pert,
            mc_episodes=mc_eps,
            out_dir=out_dir,
            model_seed=0,
        )
        naive_pol = build_naive_fifo_policy(k_window=env_cfg.k_window)
        _eval_dual_regime(
            policy=naive_pol,
            algo_name="naive_fifo",
            scenario=sc,
            env_cfg=env_cfg,
            det_pert=det_pert,
            sev_pert=sev_pert,
            mc_episodes=mc_eps,
            out_dir=out_dir,
            model_seed=0,
        )

    # 2. 限时元启发式（Memetic GA + ALNS）确定性求解 -> 静态基因双工况评测
    if args.include_meta:
        meta_limit = 5.0 if args.smoke else float(args.meta_time_limit)
        for sc in scenarios:
            env_cfg = apply_scenario_cost_rates(EnvConfig(), sc)
            ga = MemeticGASolver(
                pop_size=12 if args.smoke else 36,
                max_iters=3 if args.smoke else 80,
                time_limit_s=meta_limit,
            )
            ga_res = ga.solve(sc, env_cfg, seed=0)
            _eval_dual_regime(
                policy=ga_res.best_policy,
                algo_name="memetic_ga",
                scenario=sc,
                env_cfg=env_cfg,
                det_pert=det_pert,
                sev_pert=sev_pert,
                mc_episodes=mc_eps,
                out_dir=out_dir,
                model_seed=0,
            )
            alns = ALNSSolver(
                max_iters=10 if args.smoke else 200,
                time_limit_s=meta_limit,
            )
            alns_res = alns.solve(sc, env_cfg, seed=0)
            _eval_dual_regime(
                policy=alns_res.best_policy,
                algo_name="alns",
                scenario=sc,
                env_cfg=env_cfg,
                det_pert=det_pert,
                sev_pert=sev_pert,
                mc_episodes=mc_eps,
                out_dir=out_dir,
                model_seed=0,
            )

    # 3. MARL Track 1（Zero-Shot）与 Track 2（混训微调，梯度侧 c_N = 26/N）
    zs_ckpt = args.pretrained_ckpt
    if not zs_ckpt and args.smoke:
        # 冒烟模式无外部权重时，先在 base_26 极速训练 2 回合产出临时权重以验证全流程
        sc_26 = scenarios[0]
        ec_26 = apply_scenario_cost_rates(EnvConfig(), sc_26)
        tc_smoke = TrainConfig(
            algo_name=args.algo,
            scenario_name=sc_26.name,
            obs_mode=args.obs_mode,
            enable_transit_obs_ext=bool(args.enable_transit_obs_ext),
            rollout_episodes=2,
            total_episodes=2,
            ppo_epochs=2,
            eval_interval=2,
            eval_episodes=1,
            save_interval=2,
            seed=0,
        )
        raw_p = make_omw_env(
            sc_26, ec_26, perturbation=det_pert, enable_transit_obs_ext=tc_smoke.enable_transit_obs_ext
        )
        probe = OMWAECEnv(base_env=raw_p, obs_mode=tc_smoke.obs_mode)
        tr_tmp = create_trainer(args.algo, ec_26, tc_smoke, obs_spec=probe.obs_spec)
        fit_out = tr_tmp.fit(sc_26, results_dir=out_dir / "_smoke_train", write_csv=False)
        zs_ckpt = str(fit_out["best_ckpt"])

    if zs_ckpt:
        zs_policy = load_policy(args.algo, zs_ckpt)
        for sc in scenarios:
            env_cfg = apply_scenario_cost_rates(EnvConfig(), sc)
            _eval_dual_regime(
                policy=zs_policy,
                algo_name=f"{args.algo}_zeroshot",
                scenario=sc,
                env_cfg=env_cfg,
                det_pert=det_pert,
                sev_pert=sev_pert,
                mc_episodes=mc_eps,
                out_dir=out_dir,
                obs_mode=args.obs_mode,
                enable_transit_obs_ext=bool(args.enable_transit_obs_ext),
                model_seed=0,
            )

    if args.run_finetune or args.smoke:
        ft_eps = 2 if args.smoke else int(args.finetune_episodes)
        sc_main = scenarios[0]
        ec_main = apply_scenario_cost_rates(EnvConfig(), sc_main)
        tc_ft = TrainConfig(
            algo_name=f"{args.algo}_finetune",
            scenario_name=sc_main.name,
            obs_mode=args.obs_mode,
            enable_transit_obs_ext=bool(args.enable_transit_obs_ext),
            finetune_mode=bool(zs_ckpt),
            use_scale_grad_norm=True,
            rollout_episodes=2 if args.smoke else 16,
            total_episodes=ft_eps,
            ppo_epochs=2 if args.smoke else 5,
            eval_interval=2 if args.smoke else 32,
            eval_episodes=1 if args.smoke else 5,
            save_interval=2 if args.smoke else 64,
            seed=0,
        )
        raw_p = make_omw_env(
            sc_main, ec_main, perturbation=sev_pert, enable_transit_obs_ext=tc_ft.enable_transit_obs_ext
        )
        probe = OMWAECEnv(base_env=raw_p, obs_mode=tc_ft.obs_mode)
        tr_ft = create_trainer(args.algo, ec_main, tc_ft, obs_spec=probe.obs_spec)
        ft_res = tr_ft.fit(
            scenario=sc_main,
            scenario_list=scenarios[:3] if args.smoke else scenarios,
            results_dir=out_dir / "_finetune_runs",
            pretrained_ckpt=zs_ckpt,
            write_csv=False,
            perturbation=sev_pert,
        )
        ft_policy = load_policy(args.algo, ft_res["best_ckpt"])
        for sc in scenarios:
            env_cfg = apply_scenario_cost_rates(EnvConfig(), sc)
            _eval_dual_regime(
                policy=ft_policy,
                algo_name=f"{args.algo}_finetune",
                scenario=sc,
                env_cfg=env_cfg,
                det_pert=det_pert,
                sev_pert=sev_pert,
                mc_episodes=mc_eps,
                out_dir=out_dir,
                obs_mode=args.obs_mode,
                enable_transit_obs_ext=bool(args.enable_transit_obs_ext),
                model_seed=0,
            )

    if args.auto_plot or args.smoke:
        from utils.plotter import plot_benchmark_comparison

        figs = plot_benchmark_comparison(
            results_dir=out_dir,
            out_dir=out_dir / "comparison_figures",
            style_overrides={"dpi": 300 if args.smoke else 600},
        )
        print(f"[Multiscale] Generated {len(figs)} comparison figures -> {out_dir / 'comparison_figures'}")

    print(f"[Multiscale] Benchmark finished in {time.perf_counter() - t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
