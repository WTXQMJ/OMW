"""General discrete masked MLP actor for Transport (TA) and Assembly (AA) agents."""

from typing import Optional, Sequence

import torch
import torch.nn as nn
from torch.distributions import Categorical

from models.pa_network import _build_mlp


class MaskedMLPActor(nn.Module):
    """MLP policy head with binary action masking (-1e9 fill)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.net = _build_mlp(
            in_dim=obs_dim,
            hidden_dims=hidden_dims,
            out_dim=act_dim,
            activation=activation,
            out_gain=0.01,
        )

    def forward(
        self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute masked action logits of shape (B, act_dim)."""
        squeeze_out = obs.dim() == 1
        if squeeze_out:
            obs = obs.unsqueeze(0)
            if mask is not None and mask.dim() == 1:
                mask = mask.unsqueeze(0)

        logits = self.net(obs)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)

        return logits.squeeze(0) if squeeze_out else logits

    def get_dist(
        self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Categorical:
        """Return a masked Categorical action distribution."""
        logits = self.forward(obs, mask)
        return Categorical(logits=logits)
