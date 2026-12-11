"""QMIX 非负单调混合超网络：满足 dQ_tot / dQ_i >= 0，将三方个体 Q 值非线性混合为团队总 Q_tot。"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.env_config import EnvConfig
from config.train_config import TrainConfig
from models import resolve_obs_spec


class QMIXMixer(nn.Module):
    """基于 abs() 非负权重约束的 2 层 QMIX 超网络混合器。"""

    def __init__(
        self,
        n_agents: int = 3,
        state_dim: int = 25,
        mixing_embed_dim: int = 32,
        hypernet_embed: int = 64,
    ) -> None:
        super().__init__()
        self.n_agents = int(n_agents)
        self.state_dim = int(state_dim)
        self.embed_dim = int(mixing_embed_dim)

        # 第一层混合权重超网络与偏置超网络
        self.hyper_w1 = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),
            nn.ReLU(),
            nn.Linear(hypernet_embed, self.n_agents * self.embed_dim),
        )
        self.hyper_b1 = nn.Linear(self.state_dim, self.embed_dim)

        # 第二层混合权重超网络与状态基准偏置 V(s)
        self.hyper_w2 = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),
            nn.ReLU(),
            nn.Linear(hypernet_embed, self.embed_dim),
        )
        self.state_v = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 1),
        )

    def forward(
        self, agent_qs: torch.Tensor, states: torch.Tensor
    ) -> torch.Tensor:
        """将三方个体 Q 值 (B, 3) 与全局状态 (B, state_dim) 混合为团队总价值 Q_tot (B, 1)。"""
        batch_size = agent_qs.shape[0]
        qs = agent_qs.view(batch_size, 1, self.n_agents)

        w1 = torch.abs(self.hyper_w1(states)).view(
            batch_size, self.n_agents, self.embed_dim
        )
        b1 = self.hyper_b1(states).view(batch_size, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(qs, w1) + b1)  # (B, 1, embed_dim)

        w2 = torch.abs(self.hyper_w2(states)).view(batch_size, self.embed_dim, 1)
        v_bias = self.state_v(states).view(batch_size, 1, 1)
        q_tot = torch.bmm(hidden, w2) + v_bias  # (B, 1, 1)
        return q_tot.view(batch_size, 1)


def build_qmix_mixer(
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
) -> QMIXMixer:
    """按动态 obs_spec 构建 QMIX 非负单调混合器。"""
    spec = resolve_obs_spec(train_cfg, env_cfg, obs_spec)
    return QMIXMixer(
        n_agents=3,
        state_dim=int(spec["global_state_dim"]),
        mixing_embed_dim=int(train_cfg.qmix_mixing_embed_dim),
    )
