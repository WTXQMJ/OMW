"""异构 Actor、集中式 Critic 与去中心化局部 Critic 模型工厂（动态读取 obs_spec）。"""

from typing import Any, Dict, Optional

import torch.nn as nn

from config.env_config import EnvConfig
from config.train_config import TrainConfig
from models.central_critic import CentralizedCritic, PopArtLayer
from models.local_critic import LocalCritic
from models.mlp_actor import MaskedMLPActor
from models.pa_network import PASharedScorerActor
from models.pa_attention_network import PASlotAttentionActor


def resolve_obs_spec(
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """解析网络构建所需的观测与动作维度字典（优先读取外部 OMWAECEnv.obs_spec）。"""
    if obs_spec is not None:
        return dict(obs_spec)

    k_win = int(env_cfg.k_window)
    pa_slot_dim = 4
    base_pa_ctx_dim = 7
    ext_on = bool(getattr(train_cfg, "enable_transit_obs_ext", False))
    base_ta_dim = 11 if ext_on else 8
    base_aa_dim = 9 if ext_on else 8
    base_global_dim = 29 if ext_on else 25

    obs_mode = getattr(train_cfg, "obs_mode", "mode_b")
    if obs_mode == "mode_a":
        pa_ctx_dim = base_pa_ctx_dim + base_global_dim
        ta_obs_dim = base_ta_dim + base_global_dim
        aa_obs_dim = base_aa_dim + base_global_dim
    else:
        pa_ctx_dim = base_pa_ctx_dim
        ta_obs_dim = base_ta_dim
        aa_obs_dim = base_aa_dim

    pa_obs_dim = pa_ctx_dim + k_win * pa_slot_dim
    return {
        "obs_mode": obs_mode,
        "k_window": k_win,
        "base_pa_ctx_dim": base_pa_ctx_dim,
        "pa_ctx_dim": pa_ctx_dim,
        "pa_slot_dim": pa_slot_dim,
        "pa_obs_dim": pa_obs_dim,
        "base_ta_obs_dim": base_ta_dim,
        "ta_obs_dim": ta_obs_dim,
        "base_aa_obs_dim": base_aa_dim,
        "aa_obs_dim": aa_obs_dim,
        "obs_dims": {"PA": pa_obs_dim, "TA": ta_obs_dim, "AA": aa_obs_dim},
        "global_state_dim": base_global_dim,
        "global_state_onehot_dim": base_global_dim + 3,
        "act_dims": {"PA": k_win + 1, "TA": 3, "AA": 4},
    }


def build_actors(
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, nn.Module]:
    """按动态 obs_spec 与消融开关构建 PA、TA、AA 异构策略网络。"""
    spec = resolve_obs_spec(train_cfg, env_cfg, obs_spec)
    k_win = int(spec["k_window"])
    pa_ctx_dim = int(spec["pa_ctx_dim"])
    pa_slot_dim = int(spec["pa_slot_dim"])
    pa_obs_dim = int(spec["pa_obs_dim"])
    ta_obs_dim = int(spec["ta_obs_dim"])
    aa_obs_dim = int(spec["aa_obs_dim"])
    act_dims = spec["act_dims"]

    actor_arch = (
        train_cfg.resolve_actor_arch()
        if hasattr(train_cfg, "resolve_actor_arch")
        else train_cfg.actor_arch
    )

    if actor_arch == "shared_scorer":
        pa_actor: nn.Module = PASharedScorerActor(
            k_window=k_win,
            context_dim=pa_ctx_dim,
            slot_dim=pa_slot_dim,
            hidden_dims=train_cfg.hidden_dims,
            activation=train_cfg.activation,
        )
    elif actor_arch == "slot_attention":
        pa_actor = PASlotAttentionActor(
            k_window=k_win,
            context_dim=pa_ctx_dim,
            slot_dim=pa_slot_dim,
            hidden_dims=train_cfg.hidden_dims,
            activation=train_cfg.activation,
        )
    elif actor_arch == "mlp":
        pa_actor = MaskedMLPActor(
            obs_dim=pa_obs_dim,
            act_dim=int(act_dims["PA"]),
            hidden_dims=train_cfg.hidden_dims,
            activation=train_cfg.activation,
        )
    else:
        raise ValueError(f"Unknown actor_arch: {actor_arch}")

    ta_actor = MaskedMLPActor(
        obs_dim=ta_obs_dim,
        act_dim=int(act_dims["TA"]),
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
    )
    aa_actor = MaskedMLPActor(
        obs_dim=aa_obs_dim,
        act_dim=int(act_dims["AA"]),
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
    )
    return {"PA": pa_actor, "TA": ta_actor, "AA": aa_actor}


def build_critic(
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    base_state_dim: Optional[int] = None,
    obs_spec: Optional[Dict[str, Any]] = None,
) -> CentralizedCritic:
    """按动态 obs_spec、critic_mode 与 PopArt 开关构建集中式全局 Critic。"""
    spec = resolve_obs_spec(train_cfg, env_cfg, obs_spec)
    resolved_base_dim = (
        int(base_state_dim)
        if base_state_dim is not None
        else int(spec["global_state_dim"])
    )
    if train_cfg.critic_mode == "multi_head":
        state_dim = resolved_base_dim
    elif train_cfg.critic_mode == "shared_onehot":
        state_dim = resolved_base_dim + 3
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


def build_local_critics(
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, LocalCritic]:
    """为 IPPO 构建 PA、TA、AA 三方独立局部 Critic（各自保留可选 PopArt 归一化）。"""
    spec = resolve_obs_spec(train_cfg, env_cfg, obs_spec)
    obs_dims = spec["obs_dims"]
    return {
        ag: LocalCritic(
            obs_dim=int(obs_dims[ag]),
            hidden_dims=train_cfg.hidden_dims,
            activation=train_cfg.activation,
            use_popart=train_cfg.use_popart,
            popart_beta=train_cfg.popart_beta,
        )
        for ag in ("PA", "TA", "AA")
    }


__all__ = [
    "PASharedScorerActor",
    "MaskedMLPActor",
    "PopArtLayer",
    "CentralizedCritic",
    "LocalCritic",
    "resolve_obs_spec",
    "build_actors",
    "build_critic",
    "build_local_critics",
]
