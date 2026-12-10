"""OMW 多智能体强化学习训练、网络架构、消融开关与算法族超参配置。"""

from dataclasses import dataclass
from typing import Optional, Tuple

from config.env_config import DEVICE

# Gate-M 实测锁定的基准训练预算与更新密度常量（base_26.json 三种子定标）
E_BENCHMARK: int = 2000
ON_POLICY_EPU: int = 16
OFF_POLICY_UPE: int = 16
OFF_POLICY_WARMUP_EPISODES: int = 50


@dataclass
class TrainConfig:
    """MARL 统一训练配置：涵盖网络架构、4 组消融开关、On/Off-Policy 超参与微调模式。"""

    # Network & Critic Paradigm Switches
    actor_arch: str = "shared_scorer"
    critic_mode: str = "multi_head"  # "multi_head" (25-dim, 3 heads) | "shared_onehot" (28-dim)
    use_pointer_head: bool = True  # 消融 1：False 时强制 PA 退化为扁平 MLP
    use_popart: bool = True  # 消融 2：False 时关闭 Critic PopArt 归一化
    use_pbrs_annealing: bool = True  # 消融 3：False 时配合 pbrs_mode="none"|"fixed"
    pbrs_mode: str = "anneal"  # "anneal" | "none" (全程 alpha=0) | "fixed" (全程固定 alpha_init)
    obs_mode: str = "mode_b"  # 消融 4："mode_b" (局部隔离) | "mode_a" (中间插入全局状态)
    popart_beta: float = 1e-4
    hidden_dims: Tuple[int, ...] = (128, 128)
    activation: str = "tanh"

    # Rollout & Trajectory Collection（已通过 Gate-M 锁定：E_BENCHMARK=2000, ON_POLICY_EPU=16）
    rollout_episodes: int = ON_POLICY_EPU
    total_episodes: int = E_BENCHMARK
    off_policy_updates_per_episode: int = OFF_POLICY_UPE
    off_policy_warmup_episodes: int = OFF_POLICY_WARMUP_EPISODES
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # On-Policy (MAPPO / IPPO / Async-HAPPO) Optimization
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    ppo_clip: float = 0.2
    ppo_epochs: int = 5
    num_mini_batches: int = 4
    target_kl: float = 0.02
    entropy_coef: float = 0.01
    value_loss_coef: float = 0.5
    max_grad_norm: float = 0.5
    use_huber_loss: bool = False
    huber_delta: float = 10.0
    normalize_advantage: bool = True
    happo_clip_m: float = 0.2

    # Off-Policy & Value Decomposition (MASAC / MATD3 / Async-QMIX)
    buffer_capacity: int = 100_000
    batch_size: int = 256
    tau: float = 0.005
    sac_alpha_init: float = 0.2
    sac_auto_entropy: bool = True
    sac_target_entropy_scale: float = 0.98
    td3_policy_delay: int = 2
    td3_gumbel_tau: float = 1.0
    qmix_eps_start: float = 1.0
    qmix_eps_end: float = 0.05
    qmix_eps_anneal_frac: float = 0.6
    qmix_mixing_embed_dim: int = 32

    # Phase 3/4 微调、扩展观测与多规模混训梯度定标
    finetune_mode: bool = False
    enable_transit_obs_ext: bool = False
    use_scale_grad_norm: bool = False
    scale_grad_norm_base_n: int = 26

    # Reproducibility, Device & Evaluation
    seed: int = 42
    device: str = DEVICE
    eval_interval: int = 32
    eval_episodes: int = 5
    save_interval: int = 64
    eval_seed_start: int = 10000

    # Logging & Run Metadata
    algo_name: str = "mappo"
    scenario_name: str = "26_item"
    run_name: str = "mappo_26item"
    use_wandb: bool = False
    wandb_project: str = "omw-marl"

    def resolve_actor_arch(self) -> str:
        """结合 use_pointer_head 开关返回生效的 PA Actor 架构名称。"""
        if not self.use_pointer_head:
            return "mlp"
        return self.actor_arch

    def resolve_algo_name(self, base_algo: Optional[str] = None) -> str:
        """按 4 组消融开关自动派生清晰的归档算法名（如 mappo_wo_pointer）。"""
        name = (base_algo or self.algo_name).strip()
        suffixes = []
        if not self.use_pointer_head or self.actor_arch == "mlp":
            suffixes.append("wo_pointer")
        if not self.use_popart:
            suffixes.append("wo_popart")
        if not self.use_pbrs_annealing:
            mode_tag = self.pbrs_mode if self.pbrs_mode in ("none", "fixed") else "fixed"
            suffixes.append(f"wo_pbrs_{mode_tag}")
        if self.obs_mode == "mode_a":
            suffixes.append("mode_a")
        for s in suffixes:
            if s not in name:
                name = f"{name}_{s}"
        return name
