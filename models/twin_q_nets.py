"""离策略离散 Q 网络模块：复用 PA Pointer Head 置换等变结构，提供单 Q 与 Twin-Q（含可选 PopArt 归一化）。"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from config.env_config import EnvConfig
from config.train_config import TrainConfig
from models import resolve_obs_spec
from models.pa_network import _build_mlp


class PAPointerQNetwork(nn.Module):
    """复用 PA Pointer Head 结构的离散 Q 网络：对 Wait 与 K 个槽位分别打分输出 (B, K+1) Q 值。"""

    def __init__(
        self,
        k_window: int = 5,
        context_dim: int = 7,
        slot_dim: int = 4,
        state_dim: int = 0,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.k_window = int(k_window)
        self.context_dim = int(context_dim)
        self.slot_dim = int(slot_dim)
        self.state_dim = int(state_dim)
        self.obs_dim = self.context_dim + self.k_window * self.slot_dim
        self.act_dim = self.k_window + 1

        ctx_in_dim = self.context_dim + self.state_dim
        self.wait_net = _build_mlp(
            in_dim=ctx_in_dim,
            hidden_dims=hidden_dims,
            out_dim=1,
            activation=activation,
            out_gain=1.0,
        )
        self.slot_scorer = _build_mlp(
            in_dim=ctx_in_dim + self.slot_dim,
            hidden_dims=hidden_dims,
            out_dim=1,
            activation=activation,
            out_gain=1.0,
        )

    def output_linear_layers(self) -> List[nn.Linear]:
        """返回末层线性输出头列表，供 PopArt 重标定权重与偏置。"""
        return [self.wait_net[-1], self.slot_scorer[-1]]  # type: ignore[list-item]

    def forward(
        self, obs: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """计算全部 K+1 个动作的 Q 值张量，形状为 (B, K+1)（1D 输入自动降维）。"""
        squeeze_out = obs.dim() == 1
        if squeeze_out:
            obs = obs.unsqueeze(0)
            if state is not None and state.dim() == 1:
                state = state.unsqueeze(0)

        batch_size = obs.shape[0]
        context = obs[:, : self.context_dim]
        slots = obs[:, self.context_dim :].view(
            batch_size, self.k_window, self.slot_dim
        )
        if self.state_dim > 0:
            if state is None:
                raise ValueError("PAPointerQNetwork configured with state_dim > 0 requires state.")
            ctx_feat = torch.cat([context, state], dim=-1)
        else:
            ctx_feat = context

        q_wait = self.wait_net(ctx_feat)  # (B, 1)
        ctx_exp = ctx_feat.unsqueeze(1).expand(-1, self.k_window, -1)
        q_slots = self.slot_scorer(torch.cat([ctx_exp, slots], dim=-1)).squeeze(-1)  # (B, K)
        q_all = torch.cat([q_wait, q_slots], dim=-1)  # (B, K + 1)
        return q_all.squeeze(0) if squeeze_out else q_all


class MaskedMLPQNetwork(nn.Module):
    """通用离散动作 MLP Q 网络（供 TA、AA 及 w/o Pointer 消融下的 PA 使用）。"""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        state_dim: int = 0,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.state_dim = int(state_dim)
        self.net = _build_mlp(
            in_dim=self.obs_dim + self.state_dim,
            hidden_dims=hidden_dims,
            out_dim=self.act_dim,
            activation=activation,
            out_gain=1.0,
        )

    def output_linear_layers(self) -> List[nn.Linear]:
        """返回末层线性输出头列表，供 PopArt 重标定权重与偏置。"""
        return [self.net[-1]]  # type: ignore[list-item]

    def forward(
        self, obs: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """输出全部离散动作的 Q 值张量，形状为 (B, act_dim)。"""
        squeeze_out = obs.dim() == 1
        if squeeze_out:
            obs = obs.unsqueeze(0)
            if state is not None and state.dim() == 1:
                state = state.unsqueeze(0)

        if self.state_dim > 0:
            if state is None:
                raise ValueError("MaskedMLPQNetwork configured with state_dim > 0 requires state.")
            x = torch.cat([obs, state], dim=-1)
        else:
            x = obs
        q_all = self.net(x)
        return q_all.squeeze(0) if squeeze_out else q_all


class TwinQCritic(nn.Module):
    """离散动作 Twin-Q 评价网络（含可选标量 PopArt 自适应归一化），供 Discrete MASAC 使用。"""

    def __init__(
        self,
        q1: nn.Module,
        q2: nn.Module,
        use_popart: bool = True,
        popart_beta: float = 1e-4,
        min_sigma: float = 1e-4,
    ) -> None:
        super().__init__()
        self.q1 = q1
        self.q2 = q2
        self.use_popart = bool(use_popart)
        self.popart_beta = float(popart_beta)
        self.min_sigma = float(min_sigma)

        self.register_buffer("mu", torch.zeros(1))
        self.register_buffer("nu", torch.ones(1))
        self.register_buffer("sigma", torch.ones(1))
        self.register_buffer("debiasing_term", torch.zeros(1))

    def forward(
        self, obs: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回归一化尺度下的双 Q 向量 (q1_norm, q2_norm)。"""
        return self.q1(obs, state), self.q2(obs, state)

    def get_q_values(
        self, obs: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回反归一化至物理回报尺度的双 Q 向量 (q1_phys, q2_phys)。"""
        q1_n, q2_n = self.forward(obs, state)
        if not self.use_popart:
            return q1_n, q2_n
        return q1_n * self.sigma + self.mu, q2_n * self.sigma + self.mu

    def normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        """将物理尺度 TD 目标归一化至网络输出尺度。"""
        if not self.use_popart:
            return target
        return (target - self.mu) / self.sigma

    @torch.no_grad()
    def update_popart(self, targets: torch.Tensor) -> None:
        """更新标量 PopArt 运行统计量并同步重标定 q1/q2 末层权重保持物理输出不变。"""
        if not self.use_popart or targets.numel() == 0:
            return
        t_flat = targets.reshape(-1)
        batch_mean = t_flat.mean()
        batch_sq_mean = (t_flat * t_flat).mean()

        old_mu = self.mu.clone()
        old_sigma = self.sigma.clone()
        debias_old = float(self.debiasing_term.item())
        if debias_old == 0.0:
            self.mu.fill_(float(batch_mean.item()))
            self.nu.fill_(float(batch_sq_mean.item()))
            self.debiasing_term.fill_(1.0)
        else:
            new_debias = debias_old * (1.0 - self.popart_beta) + self.popart_beta
            w_old = (debias_old * (1.0 - self.popart_beta)) / new_debias
            w_new = self.popart_beta / new_debias
            self.mu.copy_(w_old * old_mu + w_new * batch_mean)
            self.nu.copy_(w_old * self.nu + w_new * batch_sq_mean)
            self.debiasing_term.fill_(new_debias)

        var = torch.clamp(self.nu - self.mu * self.mu, min=self.min_sigma * self.min_sigma)
        new_sigma = torch.sqrt(var)
        self.sigma.copy_(new_sigma)

        ratio = (old_sigma / new_sigma).item()
        shift = ((old_mu - self.mu) / new_sigma).item()
        for q_net in (self.q1, self.q2):
            for layer in q_net.output_linear_layers():  # type: ignore[operator]
                layer.weight.data.mul_(ratio)
                layer.bias.data.mul_(ratio).add_(shift)


def build_agent_q_net(
    agent_id: str,
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
    use_global_state: bool = False,
) -> nn.Module:
    """按动态 obs_spec 构建单个智能体的离散 Q 网络（PA 默认复用 Pointer Head）。"""
    spec = resolve_obs_spec(train_cfg, env_cfg, obs_spec)
    state_dim = int(spec["global_state_dim"]) if use_global_state else 0
    actor_arch = (
        train_cfg.resolve_actor_arch()
        if hasattr(train_cfg, "resolve_actor_arch")
        else train_cfg.actor_arch
    )

    if agent_id == "PA" and actor_arch in ("shared_scorer", "slot_attention"):
        return PAPointerQNetwork(
            k_window=int(spec["k_window"]),
            context_dim=int(spec["pa_ctx_dim"]),
            slot_dim=int(spec["pa_slot_dim"]),
            state_dim=state_dim,
            hidden_dims=train_cfg.hidden_dims,
            activation=train_cfg.activation,
        )

    return MaskedMLPQNetwork(
        obs_dim=int(spec["obs_dims"][agent_id]),
        act_dim=int(spec["act_dims"][agent_id]),
        state_dim=state_dim,
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
    )


def build_twin_q_critics(
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
    use_global_state: bool = True,
) -> Dict[str, TwinQCritic]:
    """为 Discrete MASAC 构建三方集中式 Twin-Q 评价网络字典。"""
    return {
        ag: TwinQCritic(
            q1=build_agent_q_net(
                ag, train_cfg, env_cfg, obs_spec=obs_spec, use_global_state=use_global_state
            ),
            q2=build_agent_q_net(
                ag, train_cfg, env_cfg, obs_spec=obs_spec, use_global_state=use_global_state
            ),
            use_popart=train_cfg.use_popart,
            popart_beta=train_cfg.popart_beta,
        )
        for ag in ("PA", "TA", "AA")
    }
