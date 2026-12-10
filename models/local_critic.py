"""去中心化局部 Critic 网络（含可选 PopArt 归一化），供 IPPO 三方独立价值估计使用。"""

import math
from typing import Sequence

import torch
import torch.nn as nn

from models.central_critic import PopArtLayer
from models.pa_network import _get_activation, _ortho_init


class LocalCritic(nn.Module):
    """单智能体局部观测价值网络：输入自身 obs_dim，输出标量价值（支持 PopArt 归一化）。"""

    def __init__(
        self,
        obs_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
        use_popart: bool = True,
        popart_beta: float = 1e-4,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.use_popart = bool(use_popart)

        layers = []
        cur_dim = self.obs_dim
        for h in hidden_dims:
            layers.append(_ortho_init(nn.Linear(cur_dim, h), gain=math.sqrt(2.0)))
            layers.append(_get_activation(activation))
            cur_dim = h
        self.trunk = nn.Sequential(*layers)

        if self.use_popart:
            self.v_out: nn.Module = PopArtLayer(cur_dim, 1, beta=popart_beta)
        else:
            self.v_out = _ortho_init(nn.Linear(cur_dim, 1), gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """输出归一化尺度的状态价值估计（1D 输入自动降维）。"""
        squeeze_out = obs.dim() == 1
        if squeeze_out:
            obs = obs.unsqueeze(0)
        feats = self.trunk(obs)
        val = self.v_out(feats)  # (B, 1)
        return val.squeeze(0) if squeeze_out else val

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """输出反归一化后的物理回报尺度价值估计。"""
        v_norm = self.forward(obs)
        if not self.use_popart:
            return v_norm
        assert isinstance(self.v_out, PopArtLayer)
        return self.v_out.denormalize(v_norm, head_idx=0)

    def normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        """将物理尺度 GAE 目标归一化至 forward() 输出尺度。"""
        if not self.use_popart:
            return target
        assert isinstance(self.v_out, PopArtLayer)
        return self.v_out.normalize_target(target, head_idx=0)

    @torch.no_grad()
    def update_popart(self, targets: torch.Tensor) -> None:
        """更新局部 PopArt 运行均值方差并重标定输出层权重。"""
        if not self.use_popart:
            return
        assert isinstance(self.v_out, PopArtLayer)
        self.v_out.update(targets, head_idx=0)
