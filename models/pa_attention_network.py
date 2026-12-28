# [FILE_MANIFEST]
# 模块定位：PA 轻量槽位 Cross-Attention 策略网络（支持动态 context_dim 与 pa_slot_dim=4/7）
# 核心接口：PASlotAttentionActor.forward(obs, mask) -> logits (B, K+1), get_distribution(obs, mask)
# 依赖关系：仅依赖 PyTorch / numpy 与 models/pa_network.py 工具函数，零侵入 env/

"""轻量结构感知 PA Cross-Attention 策略网络（置换等变，支持变规模与 DAG 槽位扩展特征）。"""

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from models.pa_network import _build_mlp, _ortho_init


class PASlotAttentionActor(nn.Module):
    """以全局/局部 context 为 Query、K 个候选槽位为 Key/Value 的轻量 Cross-Attention PA Actor。"""

    def __init__(
        self,
        k_window: int = 5,
        context_dim: int = 8,
        slot_dim: int = 7,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
        embed_dim: int = 64,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.k_window = int(k_window)
        self.context_dim = int(context_dim)
        self.slot_dim = int(slot_dim)
        self.obs_dim = self.context_dim + self.k_window * self.slot_dim
        self.act_dim = self.k_window + 1
        self.embed_dim = int(embed_dim)

        self.ctx_proj = nn.Sequential(
            _ortho_init(nn.Linear(self.context_dim, self.embed_dim), gain=np.sqrt(2.0)),
            nn.LayerNorm(self.embed_dim),
            nn.Tanh(),
        )
        self.slot_proj = nn.Sequential(
            _ortho_init(nn.Linear(self.slot_dim, self.embed_dim), gain=np.sqrt(2.0)),
            nn.LayerNorm(self.embed_dim),
            nn.Tanh(),
        )
        # 轻量单层 Cross-Attention：context 聚合 K 个候选槽位的竞争与拓扑松弛信息
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=int(num_heads),
            batch_first=True,
        )
        self.ctx_norm = nn.LayerNorm(self.embed_dim)

        self.wait_net = _build_mlp(
            in_dim=self.embed_dim,
            hidden_dims=hidden_dims,
            out_dim=1,
            activation=activation,
            out_gain=0.01,
        )
        self.slot_scorer = _build_mlp(
            in_dim=self.embed_dim * 2,
            hidden_dims=hidden_dims,
            out_dim=1,
            activation=activation,
            out_gain=0.01,
        )

    def forward(
        self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """计算带硬掩码的动作 logits，形状为 (B, K + 1)。"""
        squeeze_out = obs.dim() == 1
        if squeeze_out:
            obs = obs.unsqueeze(0)
            if mask is not None and mask.dim() == 1:
                mask = mask.unsqueeze(0)

        batch_size = obs.shape[0]
        context = obs[:, : self.context_dim]
        slots = obs[:, self.context_dim :].view(
            batch_size, self.k_window, self.slot_dim
        )

        q = self.ctx_proj(context).unsqueeze(1)  # (B, 1, D)
        kv = self.slot_proj(slots)  # (B, K, D)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        ctx_fused = self.ctx_norm(q + attn_out).squeeze(1)  # (B, D)

        logit_wait = self.wait_net(ctx_fused)  # (B, 1)
        ctx_exp = ctx_fused.unsqueeze(1).expand(-1, self.k_window, -1)  # (B, K, D)
        slot_logits = self.slot_scorer(torch.cat([ctx_exp, kv], dim=-1)).squeeze(-1)
        logits = torch.cat([logit_wait, slot_logits], dim=-1)  # (B, K + 1)

        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)
        if squeeze_out:
            return logits.squeeze(0)
        return logits

    def get_dist(
        self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Categorical:
        """返回带非法动作掩码的 Categorical 策略分布（与 PASharedScorerActor 接口一致）。"""
        logits = self.forward(obs, mask)
        return Categorical(logits=logits)

    get_distribution = get_dist
