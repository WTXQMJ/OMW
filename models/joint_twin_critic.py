"""集中式联合 Twin-Q Critic 网络（含可选 PopArt），供 Discrete MATD3 联合动作估值使用。"""

from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from config.env_config import EnvConfig
from config.train_config import TrainConfig
from models import resolve_obs_spec
from models.central_critic import PopArtLayer
from models.pa_network import _get_activation, _ortho_init


class _JointQBranch(nn.Module):
    """单分支联合 Q 网络：输入 [s_global, a_PA, a_TA, a_AA] 输出标量价值。"""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
        use_popart: bool = True,
        popart_beta: float = 1e-4,
    ) -> None:
        super().__init__()
        self.use_popart = bool(use_popart)
        layers = []
        cur_dim = int(in_dim)
        for h in hidden_dims:
            layers.append(_ortho_init(nn.Linear(cur_dim, h), gain=2.0**0.5))
            layers.append(_get_activation(activation))
            cur_dim = h
        self.trunk = nn.Sequential(*layers)

        if self.use_popart:
            self.q_out: nn.Module = PopArtLayer(cur_dim, 1, beta=popart_beta)
        else:
            self.q_out = _ortho_init(nn.Linear(cur_dim, 1), gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_out(self.trunk(x))

    def denormalize(self, q_norm: torch.Tensor) -> torch.Tensor:
        if not self.use_popart:
            return q_norm
        assert isinstance(self.q_out, PopArtLayer)
        return self.q_out.denormalize(q_norm, head_idx=0)

    def normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        if not self.use_popart:
            return target
        assert isinstance(self.q_out, PopArtLayer)
        return self.q_out.normalize_target(target, head_idx=0)

    @torch.no_grad()
    def update_popart(self, targets: torch.Tensor) -> None:
        if not self.use_popart:
            return
        assert isinstance(self.q_out, PopArtLayer)
        self.q_out.update(targets, head_idx=0)


class JointTwinCritic(nn.Module):
    """MATD3 集中式联合 Twin-Q 网络：输入全局状态与三方 One-Hot/Gumbel 动作拼接向量。"""

    def __init__(
        self,
        state_dim: int,
        joint_act_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
        use_popart: bool = True,
        popart_beta: float = 1e-4,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.joint_act_dim = int(joint_act_dim)
        self.use_popart = bool(use_popart)
        in_dim = self.state_dim + self.joint_act_dim

        self.q1 = _JointQBranch(
            in_dim=in_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            use_popart=use_popart,
            popart_beta=popart_beta,
        )
        self.q2 = _JointQBranch(
            in_dim=in_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            use_popart=use_popart,
            popart_beta=popart_beta,
        )

    def forward(
        self, state: torch.Tensor, joint_actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回归一化尺度下的双联合 Q 值 (q1, q2)，形状均为 (B, 1)。"""
        x = torch.cat([state, joint_actions], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_forward(
        self, state: torch.Tensor, joint_actions: torch.Tensor
    ) -> torch.Tensor:
        """仅前向计算 Q1 分支（供 MATD3 Actor 策略梯度反传使用）。"""
        x = torch.cat([state, joint_actions], dim=-1)
        return self.q1(x)

    def get_q_values(
        self, state: torch.Tensor, joint_actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回反归一化至物理尺度的双联合 Q 值 (q1_phys, q2_phys)。"""
        q1_n, q2_n = self.forward(state, joint_actions)
        return self.q1.denormalize(q1_n), self.q2.denormalize(q2_n)

    def normalize_target(
        self, target: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """将物理 TD 目标分别归一化至 q1/q2 输出尺度。"""
        return self.q1.normalize_target(target), self.q2.normalize_target(target)

    @torch.no_grad()
    def update_popart(self, targets: torch.Tensor) -> None:
        """同步更新 q1 与 q2 的 PopArt 运行统计量。"""
        self.q1.update_popart(targets)
        self.q2.update_popart(targets)


def build_joint_twin_critic(
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
) -> JointTwinCritic:
    """按动态 obs_spec 构建 MATD3 集中式联合 Twin-Q 网络。"""
    spec = resolve_obs_spec(train_cfg, env_cfg, obs_spec)
    act_dims = spec["act_dims"]
    joint_act_dim = int(act_dims["PA"]) + int(act_dims["TA"]) + int(act_dims["AA"])
    return JointTwinCritic(
        state_dim=int(spec["global_state_dim"]),
        joint_act_dim=joint_act_dim,
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
        use_popart=train_cfg.use_popart,
        popart_beta=train_cfg.popart_beta,
    )
