"""Centralized Critic with PopArt value normalization for CTDE MARL."""

import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.pa_network import _get_activation, _ortho_init


class PopArtLayer(nn.Module):
    """Output linear layer with adaptive PopArt return normalization."""

    def __init__(
        self,
        in_features: int,
        out_features: int = 1,
        beta: float = 1e-4,
        min_sigma: float = 1e-4,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.beta = beta
        self.min_sigma = min_sigma

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.orthogonal_(self.weight, gain=1.0)

        self.register_buffer("mu", torch.zeros(out_features))
        self.register_buffer("nu", torch.ones(out_features))
        self.register_buffer("sigma", torch.ones(out_features))
        self.register_buffer("debiasing_term", torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return normalized value predictions."""
        return F.linear(x, self.weight, self.bias)

    def denormalize(
        self, v_norm: torch.Tensor, head_idx: Optional[int] = None
    ) -> torch.Tensor:
        """Convert normalized value predictions back to physical return scale."""
        if head_idx is not None:
            return v_norm * self.sigma[head_idx] + self.mu[head_idx]
        return v_norm * self.sigma + self.mu

    def normalize_target(
        self, target: torch.Tensor, head_idx: Optional[int] = None
    ) -> torch.Tensor:
        """Normalize unscaled GAE targets for critic regression."""
        if head_idx is not None:
            return (target - self.mu[head_idx]) / self.sigma[head_idx]
        return (target - self.mu) / self.sigma

    @torch.no_grad()
    def update(self, targets: torch.Tensor, head_idx: Optional[int] = None) -> None:
        """Update running mean/std and rescale weights to preserve unnormalized outputs."""
        if targets.numel() == 0:
            return

        if head_idx is not None:
            t_flat = targets.reshape(-1)
            batch_mean = t_flat.mean()
            batch_sq_mean = (t_flat * t_flat).mean()

            old_mu = self.mu[head_idx].clone()
            old_sigma = self.sigma[head_idx].clone()

            debias_old = float(self.debiasing_term[head_idx].item())
            if debias_old == 0.0:
                self.mu[head_idx] = batch_mean
                self.nu[head_idx] = batch_sq_mean
                self.debiasing_term[head_idx] = 1.0
            else:
                new_debias = debias_old * (1.0 - self.beta) + self.beta
                w_old = (debias_old * (1.0 - self.beta)) / new_debias
                w_new = self.beta / new_debias
                self.mu[head_idx] = w_old * old_mu + w_new * batch_mean
                self.nu[head_idx] = w_old * self.nu[head_idx] + w_new * batch_sq_mean
                self.debiasing_term[head_idx] = new_debias

            var = torch.clamp(
                self.nu[head_idx] - self.mu[head_idx] * self.mu[head_idx],
                min=self.min_sigma * self.min_sigma,
            )
            new_sigma = torch.sqrt(var)
            self.sigma[head_idx] = new_sigma

            ratio = old_sigma / new_sigma
            self.weight.data[head_idx].mul_(ratio)
            self.bias.data[head_idx] = (
                old_sigma * self.bias.data[head_idx] + old_mu - self.mu[head_idx]
            ) / new_sigma
            return

        # Full vector update (out_features == 1 or multi-head simultaneous update)
        t_mat = targets.view(-1, self.out_features)
        batch_mean = t_mat.mean(dim=0)
        batch_sq_mean = (t_mat * t_mat).mean(dim=0)

        old_mu = self.mu.clone()
        old_sigma = self.sigma.clone()

        for j in range(self.out_features):
            debias_old = float(self.debiasing_term[j].item())
            if debias_old == 0.0:
                self.mu[j] = batch_mean[j]
                self.nu[j] = batch_sq_mean[j]
                self.debiasing_term[j] = 1.0
            else:
                new_debias = debias_old * (1.0 - self.beta) + self.beta
                w_old = (debias_old * (1.0 - self.beta)) / new_debias
                w_new = self.beta / new_debias
                self.mu[j] = w_old * old_mu[j] + w_new * batch_mean[j]
                self.nu[j] = w_old * self.nu[j] + w_new * batch_sq_mean[j]
                self.debiasing_term[j] = new_debias

        var = torch.clamp(self.nu - self.mu * self.mu, min=self.min_sigma * self.min_sigma)
        new_sigma = torch.sqrt(var)
        self.sigma.copy_(new_sigma)

        ratio = (old_sigma / new_sigma).unsqueeze(-1)
        self.weight.data.mul_(ratio)
        self.bias.data.copy_((old_sigma * self.bias.data + old_mu - self.mu) / new_sigma)


class CentralizedCritic(nn.Module):
    """Centralized value network supporting multi_head (25->3) and shared_onehot (28->1)."""

    AGENT_TO_HEAD = {"PA": 0, "TA": 1, "AA": 2}

    def __init__(
        self,
        state_dim: int = 25,
        critic_mode: str = "multi_head",
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
        use_popart: bool = True,
        popart_beta: float = 1e-4,
    ) -> None:
        super().__init__()
        if critic_mode not in ("multi_head", "shared_onehot"):
            raise ValueError(f"Unsupported critic_mode: {critic_mode}")
        self.state_dim = state_dim
        self.critic_mode = critic_mode
        self.use_popart = use_popart
        self.num_heads = 3 if critic_mode == "multi_head" else 1

        layers = []
        cur_dim = state_dim
        for h in hidden_dims:
            layers.append(_ortho_init(nn.Linear(cur_dim, h), gain=math.sqrt(2.0)))
            layers.append(_get_activation(activation))
            cur_dim = h
        self.trunk = nn.Sequential(*layers)

        if use_popart:
            self.v_out: nn.Module = PopArtLayer(
                cur_dim, self.num_heads, beta=popart_beta
            )
        else:
            self.v_out = _ortho_init(nn.Linear(cur_dim, self.num_heads), gain=1.0)

    def _resolve_head(self, agent_id: Optional[str]) -> Optional[int]:
        if self.critic_mode == "shared_onehot":
            return 0
        if agent_id is None:
            return None
        return self.AGENT_TO_HEAD[agent_id]

    def forward(
        self, state: torch.Tensor, agent_id: Optional[str] = None
    ) -> torch.Tensor:
        """Return normalized value estimate(s)."""
        squeeze_out = state.dim() == 1
        if squeeze_out:
            state = state.unsqueeze(0)

        feats = self.trunk(state)
        vals = self.v_out(feats)  # (B, num_heads)

        head_idx = self._resolve_head(agent_id)
        if head_idx is not None:
            vals = vals[:, head_idx : head_idx + 1]

        return vals.squeeze(0) if squeeze_out else vals

    def get_value(
        self, state: torch.Tensor, agent_id: Optional[str] = None
    ) -> torch.Tensor:
        """Return unnormalized (physical-scale) value estimate(s)."""
        v_norm = self.forward(state, agent_id=agent_id)
        if not self.use_popart:
            return v_norm
        assert isinstance(self.v_out, PopArtLayer)
        head_idx = self._resolve_head(agent_id)
        return self.v_out.denormalize(v_norm, head_idx=head_idx)

    def normalize_target(
        self, target: torch.Tensor, agent_id: Optional[str] = None
    ) -> torch.Tensor:
        """Normalize return targets to match forward() scale."""
        if not self.use_popart:
            return target
        assert isinstance(self.v_out, PopArtLayer)
        head_idx = self._resolve_head(agent_id)
        return self.v_out.normalize_target(target, head_idx=head_idx)

    @torch.no_grad()
    def update_popart(
        self, targets: torch.Tensor, agent_id: Optional[str] = None
    ) -> None:
        """Update PopArt running statistics for the given agent head."""
        if not self.use_popart:
            return
        assert isinstance(self.v_out, PopArtLayer)
        head_idx = self._resolve_head(agent_id)
        self.v_out.update(targets, head_idx=head_idx)
