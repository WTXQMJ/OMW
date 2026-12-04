"""Permutation-equivariant Shared-Scorer Actor network for Production Agent (PA)."""

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _get_activation(name: str) -> nn.Module:
    name_low = name.lower()
    if name_low == "tanh":
        return nn.Tanh()
    if name_low == "relu":
        return nn.ReLU()
    if name_low == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")


def _ortho_init(layer: nn.Linear, gain: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    activation: str = "tanh",
    out_gain: float = 0.01,
) -> nn.Sequential:
    layers = []
    cur_dim = in_dim
    for h in hidden_dims:
        layers.append(_ortho_init(nn.Linear(cur_dim, h), gain=np.sqrt(2.0)))
        layers.append(_get_activation(activation))
        cur_dim = h
    layers.append(_ortho_init(nn.Linear(cur_dim, out_dim), gain=out_gain))
    return nn.Sequential(*layers)


class PASharedScorerActor(nn.Module):
    """Shared-scorer actor for PA: Context(7) + Slot_k(4) -> logit_k, Context(7) -> logit_0."""

    def __init__(
        self,
        k_window: int = 5,
        context_dim: int = 7,
        slot_dim: int = 4,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.k_window = k_window
        self.context_dim = context_dim
        self.slot_dim = slot_dim
        self.obs_dim = context_dim + k_window * slot_dim
        self.act_dim = k_window + 1

        self.wait_net = _build_mlp(
            in_dim=context_dim,
            hidden_dims=hidden_dims,
            out_dim=1,
            activation=activation,
            out_gain=0.01,
        )
        self.slot_scorer = _build_mlp(
            in_dim=context_dim + slot_dim,
            hidden_dims=hidden_dims,
            out_dim=1,
            activation=activation,
            out_gain=0.01,
        )

    def forward(
        self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute masked action logits of shape (B, K + 1)."""
        squeeze_out = obs.dim() == 1
        if squeeze_out:
            obs = obs.unsqueeze(0)
            if mask is not None and mask.dim() == 1:
                mask = mask.unsqueeze(0)

        batch_size = obs.shape[0]
        context = obs[:, : self.context_dim]  # (B, 7)
        slots = obs[:, self.context_dim :].view(
            batch_size, self.k_window, self.slot_dim
        )  # (B, K, 4)

        logit_wait = self.wait_net(context)  # (B, 1)

        ctx_exp = context.unsqueeze(1).expand(-1, self.k_window, -1)  # (B, K, 7)
        pair_in = torch.cat([ctx_exp, slots], dim=-1)  # (B, K, 11)
        slot_logits = self.slot_scorer(pair_in).squeeze(-1)  # (B, K)

        logits = torch.cat([logit_wait, slot_logits], dim=-1)  # (B, K + 1)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)

        return logits.squeeze(0) if squeeze_out else logits

    def get_dist(
        self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Categorical:
        """Return a masked Categorical action distribution."""
        logits = self.forward(obs, mask)
        return Categorical(logits=logits)
