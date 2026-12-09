"""Training, network architecture, and logging configuration for OMW MARL."""

from dataclasses import dataclass
from typing import Tuple

from config.env_config import DEVICE


@dataclass
class TrainConfig:
    """Hyperparameters and modular switches for MAPPO and baseline algorithms."""

    # Network & Critic Paradigm Switches
    actor_arch: str = "shared_scorer"
    critic_mode: str = "multi_head"  # "multi_head" (25-dim, 3 heads) | "shared_onehot" (28-dim)
    use_popart: bool = True
    popart_beta: float = 1e-4
    hidden_dims: Tuple[int, ...] = (128, 128)
    activation: str = "tanh"

    # Rollout & Trajectory Collection (Gate-M 调试初值，待 CP-1B.2 实测拐点后正式锁定)
    rollout_episodes: int = 16
    total_episodes: int = 2000
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # PPO Optimization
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

    # Reproducibility, Device & Evaluation
    seed: int = 42
    device: str = DEVICE
    eval_interval: int = 25
    eval_episodes: int = 10
    save_interval: int = 50
    eval_seed_start: int = 10000

    # Logging & Run Metadata
    algo_name: str = "mappo"
    scenario_name: str = "26_item"
    run_name: str = "mappo_26item"
    use_wandb: bool = False
    wandb_project: str = "omw-marl"
