"""Model factory functions for heterogeneous actors and centralized critics."""

from typing import Dict

import torch.nn as nn

from config.env_config import EnvConfig
from config.train_config import TrainConfig
from models.central_critic import CentralizedCritic
from models.mlp_actor import MaskedMLPActor
from models.pa_network import PASharedScorerActor


def build_actors(
    train_cfg: TrainConfig, env_cfg: EnvConfig
) -> Dict[str, nn.Module]:
    """Instantiate heterogeneous actor networks for PA, TA, and AA."""
    pa_obs_dim = 7 + 4 * env_cfg.k_window
    pa_act_dim = env_cfg.k_window + 1

    if train_cfg.actor_arch == "shared_scorer":
        pa_actor: nn.Module = PASharedScorerActor(
            k_window=env_cfg.k_window,
            context_dim=7,
            slot_dim=4,
            hidden_dims=train_cfg.hidden_dims,
            activation=train_cfg.activation,
        )
    elif train_cfg.actor_arch == "mlp":
        pa_actor = MaskedMLPActor(
            obs_dim=pa_obs_dim,
            act_dim=pa_act_dim,
            hidden_dims=train_cfg.hidden_dims,
            activation=train_cfg.activation,
        )
    else:
        raise ValueError(f"Unknown actor_arch: {train_cfg.actor_arch}")

    ta_actor = MaskedMLPActor(
        obs_dim=8,
        act_dim=3,
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
    )
    aa_actor = MaskedMLPActor(
        obs_dim=8,
        act_dim=4,
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
    )
    return {"PA": pa_actor, "TA": ta_actor, "AA": aa_actor}


def build_critic(
    train_cfg: TrainConfig, env_cfg: EnvConfig, base_state_dim: int = 25
) -> CentralizedCritic:
    """Instantiate centralized critic based on critic_mode and PopArt settings."""
    if train_cfg.critic_mode == "multi_head":
        state_dim = base_state_dim
    elif train_cfg.critic_mode == "shared_onehot":
        state_dim = base_state_dim + 3
    else:
        raise ValueError(f"Unknown critic_mode: {train_cfg.critic_mode}")

    return CentralizedCritic(
        state_dim=state_dim,
        critic_mode=train_cfg.critic_mode,
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
        use_popart=train_cfg.use_popart,
        popart_beta=train_cfg.popart_beta,
    )


__all__ = [
    "PASharedScorerActor",
    "MaskedMLPActor",
    "PopArtLayer",
    "CentralizedCritic",
    "build_actors",
    "build_critic",
]
