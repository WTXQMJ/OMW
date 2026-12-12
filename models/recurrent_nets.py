"""残差 GRU 记忆增强网络与 Phase 2 -> Phase 3 安全列扩展热启动权重加载器。"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from config.env_config import EnvConfig
from config.train_config import TrainConfig
from models import resolve_obs_spec
from models.central_critic import PopArtLayer
from models.pa_network import _build_mlp, _get_activation, _ortho_init


def safe_load_with_column_expansion(
    target_module: nn.Module,
    source_state: Dict[str, torch.Tensor],
    layout_mode: str = "append",
    onehot_tail_dim: int = 3,
) -> Dict[str, List[str]]:
    """安全列扩展热启动加载器：旧权重拷入对应列，新增列零初始化，完整保留 PopArt 统计量。

    layout_mode:
      - "append": TA (8->11), AA (8->9), multi_head Critic (25->29)，旧列拷入 [0:old_in]，新列置 0。
      - "insert_before_onehot": shared_onehot Critic (28->32)，旧 [0:25] 拷入 [0:25]，
        新列 [25:29] 置 0，旧 [25:28] (One-Hot 权重) 平移拷入 [29:32]。
    """
    dst_state = target_module.state_dict()
    loaded_keys: List[str] = []
    expanded_keys: List[str] = []
    skipped_keys: List[str] = []

    for key, src_tensor in source_state.items():
        if key not in dst_state:
            skipped_keys.append(key)
            continue
        dst_tensor = dst_state[key]
        if src_tensor.shape == dst_tensor.shape:
            dst_state[key] = src_tensor.to(dtype=dst_tensor.dtype, device=dst_tensor.device).clone()
            loaded_keys.append(key)
            continue

        # 仅对 2D 线性层输入列扩展（out_features 一致且 new_in > old_in）执行安全列扩展
        if (
            src_tensor.dim() == 2
            and dst_tensor.dim() == 2
            and src_tensor.shape[0] == dst_tensor.shape[0]
            and dst_tensor.shape[1] > src_tensor.shape[1]
        ):
            new_w = torch.zeros_like(dst_tensor)
            src_dev = src_tensor.to(dtype=dst_tensor.dtype, device=dst_tensor.device)
            old_in = int(src_dev.shape[1])
            new_in = int(dst_tensor.shape[1])

            if layout_mode == "insert_before_onehot" and old_in > onehot_tail_dim:
                base_dim = old_in - onehot_tail_dim
                new_w[:, :base_dim] = src_dev[:, :base_dim]
                new_w[:, new_in - onehot_tail_dim :] = src_dev[:, base_dim:]
            else:
                new_w[:, :old_in] = src_dev

            dst_state[key] = new_w
            expanded_keys.append(f"{key}:{tuple(src_tensor.shape)}->{tuple(dst_tensor.shape)}")
        else:
            skipped_keys.append(
                f"{key}:{tuple(src_tensor.shape)}!={tuple(dst_tensor.shape)}"
            )

    target_module.load_state_dict(dst_state, strict=False)
    return {
        "loaded": loaded_keys,
        "expanded": expanded_keys,
        "skipped": skipped_keys,
    }


class ResidualGRUBlock(nn.Module):
    """零初始化门控残差 GRU 块：热启动初期严格退化为恒等映射，避免破坏预训练特征。"""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.gru = nn.GRU(self.hidden_dim, self.hidden_dim, batch_first=True)
        self.res_gate = nn.Parameter(torch.zeros(1))

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """初始化全零隐状态 (1, B, H)。"""
        return torch.zeros(1, batch_size, self.hidden_dim, device=device)

    def forward(
        self, x: torch.Tensor, h: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """支持 (B, H) 单步与 (B, T, H) 序列块前向，返回 (out, h_next)。"""
        is_step = x.dim() == 2
        if is_step:
            x_seq = x.unsqueeze(1)
        else:
            x_seq = x

        batch_size = x_seq.shape[0]
        if h is None:
            h = self.init_hidden(batch_size, x_seq.device)

        gru_out, h_next = self.gru(x_seq, h)
        out_seq = x_seq + torch.tanh(self.res_gate) * gru_out
        return (out_seq.squeeze(1) if is_step else out_seq), h_next


class RecurrentPASharedScorerActor(nn.Module):
    """残差 GRU 增强版 PA Pointer Head Actor：对上下文编码注入时间记忆并保持槽位置换等变。"""

    def __init__(
        self,
        k_window: int = 5,
        context_dim: int = 7,
        slot_dim: int = 4,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.k_window = int(k_window)
        self.context_dim = int(context_dim)
        self.slot_dim = int(slot_dim)
        self.obs_dim = self.context_dim + self.k_window * self.slot_dim
        self.act_dim = self.k_window + 1
        h_dim = int(hidden_dims[-1]) if hidden_dims else 128
        self.hidden_dim = h_dim

        # 上下文编码器 + 残差 GRU
        enc_layers: List[nn.Module] = []
        cur = self.context_dim
        for h in hidden_dims:
            enc_layers.append(_ortho_init(nn.Linear(cur, int(h)), gain=math.sqrt(2.0)))
            enc_layers.append(_get_activation(activation))
            cur = int(h)
        self.ctx_encoder = nn.Sequential(*enc_layers)
        self.gru_block = ResidualGRUBlock(h_dim)

        self.wait_head = _ortho_init(nn.Linear(h_dim, 1), gain=0.01)
        self.slot_scorer = _build_mlp(
            in_dim=h_dim + self.slot_dim,
            hidden_dims=(h_dim,),
            out_dim=1,
            activation=activation,
            out_gain=0.01,
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.gru_block.init_hidden(batch_size, device)

    def forward_seq(
        self,
        obs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """支持 (B, D) 单步或 (B, T, D) 序列块前向，返回 (masked_logits, h_next)。"""
        is_1d = obs.dim() == 1
        is_2d = obs.dim() == 2
        if is_1d:
            obs_seq = obs.unsqueeze(0).unsqueeze(0)
            mask_seq = mask.unsqueeze(0).unsqueeze(0) if mask is not None else None
        elif is_2d:
            obs_seq = obs.unsqueeze(1)
            mask_seq = mask.unsqueeze(1) if mask is not None else None
        else:
            obs_seq = obs
            mask_seq = mask

        bsz, seq_len, _ = obs_seq.shape
        ctx = obs_seq[:, :, : self.context_dim]
        slots = obs_seq[:, :, self.context_dim :].view(
            bsz, seq_len, self.k_window, self.slot_dim
        )

        ctx_feat = self.ctx_encoder(ctx)
        ctx_mem, h_next = self.gru_block(ctx_feat, h)

        logit_wait = self.wait_head(ctx_mem)  # (B, T, 1)
        ctx_exp = ctx_mem.unsqueeze(2).expand(-1, -1, self.k_window, -1)
        slot_logits = self.slot_scorer(torch.cat([ctx_exp, slots], dim=-1)).squeeze(-1)
        logits = torch.cat([logit_wait, slot_logits], dim=-1)

        if mask_seq is not None:
            logits = logits.masked_fill(mask_seq == 0, -1e9)

        if is_1d:
            return logits.squeeze(0).squeeze(0), h_next
        if is_2d:
            return logits.squeeze(1), h_next
        return logits, h_next

    def forward(
        self,
        obs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits, _ = self.forward_seq(obs, mask, h)
        return logits

    def get_dist(
        self,
        obs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
    ) -> Categorical:
        logits, _ = self.forward_seq(obs, mask, h)
        return Categorical(logits=logits)


class RecurrentMaskedMLPActor(nn.Module):
    """残差 GRU 增强版离散掩码 MLP Actor（用于 TA、AA 及 w/o Pointer 下的 PA）。"""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        h_dim = int(hidden_dims[-1]) if hidden_dims else 128
        self.hidden_dim = h_dim

        enc_layers: List[nn.Module] = []
        cur = self.obs_dim
        for h in hidden_dims:
            enc_layers.append(_ortho_init(nn.Linear(cur, int(h)), gain=math.sqrt(2.0)))
            enc_layers.append(_get_activation(activation))
            cur = int(h)
        self.encoder = nn.Sequential(*enc_layers)
        self.gru_block = ResidualGRUBlock(h_dim)
        self.logits_head = _ortho_init(nn.Linear(h_dim, self.act_dim), gain=0.01)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.gru_block.init_hidden(batch_size, device)

    def forward_seq(
        self,
        obs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        is_1d = obs.dim() == 1
        is_2d = obs.dim() == 2
        if is_1d:
            obs_seq = obs.unsqueeze(0).unsqueeze(0)
            mask_seq = mask.unsqueeze(0).unsqueeze(0) if mask is not None else None
        elif is_2d:
            obs_seq = obs.unsqueeze(1)
            mask_seq = mask.unsqueeze(1) if mask is not None else None
        else:
            obs_seq = obs
            mask_seq = mask

        feat = self.encoder(obs_seq)
        mem, h_next = self.gru_block(feat, h)
        logits = self.logits_head(mem)
        if mask_seq is not None:
            logits = logits.masked_fill(mask_seq == 0, -1e9)

        if is_1d:
            return logits.squeeze(0).squeeze(0), h_next
        if is_2d:
            return logits.squeeze(1), h_next
        return logits, h_next

    def forward(
        self,
        obs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits, _ = self.forward_seq(obs, mask, h)
        return logits

    def get_dist(
        self,
        obs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
    ) -> Categorical:
        logits, _ = self.forward_seq(obs, mask, h)
        return Categorical(logits=logits)


class RecurrentCentralizedCritic(nn.Module):
    """残差 GRU 增强版集中式 Critic（支持 multi_head / shared_onehot 与 PopArt）。"""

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
        self.state_dim = int(state_dim)
        self.critic_mode = critic_mode
        self.use_popart = bool(use_popart)
        self.num_heads = 3 if critic_mode == "multi_head" else 1
        h_dim = int(hidden_dims[-1]) if hidden_dims else 128
        self.hidden_dim = h_dim

        layers: List[nn.Module] = []
        cur = self.state_dim
        for h in hidden_dims:
            layers.append(_ortho_init(nn.Linear(cur, int(h)), gain=math.sqrt(2.0)))
            layers.append(_get_activation(activation))
            cur = int(h)
        self.trunk = nn.Sequential(*layers)
        self.gru_block = ResidualGRUBlock(h_dim)

        if self.use_popart:
            self.v_out: nn.Module = PopArtLayer(
                h_dim, self.num_heads, beta=popart_beta
            )
        else:
            self.v_out = _ortho_init(nn.Linear(h_dim, self.num_heads), gain=1.0)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.gru_block.init_hidden(batch_size, device)

    def _resolve_head(self, agent_id: Optional[str]) -> Optional[int]:
        if self.critic_mode == "shared_onehot":
            return 0
        if agent_id is None:
            return None
        return self.AGENT_TO_HEAD[agent_id]

    def forward_seq(
        self,
        state: torch.Tensor,
        agent_id: Optional[str] = None,
        h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        is_1d = state.dim() == 1
        is_2d = state.dim() == 2
        if is_1d:
            st_seq = state.unsqueeze(0).unsqueeze(0)
        elif is_2d:
            st_seq = state.unsqueeze(1)
        else:
            st_seq = state

        feat = self.trunk(st_seq)
        mem, h_next = self.gru_block(feat, h)
        vals = self.v_out(mem)  # (B, T, num_heads)

        head_idx = self._resolve_head(agent_id)
        if head_idx is not None:
            vals = vals[:, :, head_idx : head_idx + 1]

        if is_1d:
            return vals.squeeze(0).squeeze(0), h_next
        if is_2d:
            return vals.squeeze(1), h_next
        return vals, h_next

    def forward(
        self,
        state: torch.Tensor,
        agent_id: Optional[str] = None,
        h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        vals, _ = self.forward_seq(state, agent_id=agent_id, h=h)
        return vals

    def get_value(
        self,
        state: torch.Tensor,
        agent_id: Optional[str] = None,
        h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (反归一化物理价值, h_next)。"""
        v_norm, h_next = self.forward_seq(state, agent_id=agent_id, h=h)
        if not self.use_popart:
            return v_norm, h_next
        assert isinstance(self.v_out, PopArtLayer)
        head_idx = self._resolve_head(agent_id)
        return self.v_out.denormalize(v_norm, head_idx=head_idx), h_next

    def normalize_target(
        self, target: torch.Tensor, agent_id: Optional[str] = None
    ) -> torch.Tensor:
        if not self.use_popart:
            return target
        assert isinstance(self.v_out, PopArtLayer)
        head_idx = self._resolve_head(agent_id)
        return self.v_out.normalize_target(target, head_idx=head_idx)

    @torch.no_grad()
    def update_popart(
        self, targets: torch.Tensor, agent_id: Optional[str] = None
    ) -> None:
        if not self.use_popart:
            return
        assert isinstance(self.v_out, PopArtLayer)
        head_idx = self._resolve_head(agent_id)
        self.v_out.update(targets, head_idx=head_idx)


def build_recurrent_actors(
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, nn.Module]:
    """按动态 obs_spec 构建 PA/TA/AA 三方残差 GRU Actor 网络。"""
    spec = resolve_obs_spec(train_cfg, env_cfg, obs_spec)
    actor_arch = (
        train_cfg.resolve_actor_arch()
        if hasattr(train_cfg, "resolve_actor_arch")
        else train_cfg.actor_arch
    )
    if actor_arch == "shared_scorer":
        pa_actor: nn.Module = RecurrentPASharedScorerActor(
            k_window=int(spec["k_window"]),
            context_dim=int(spec["pa_ctx_dim"]),
            slot_dim=int(spec["pa_slot_dim"]),
            hidden_dims=train_cfg.hidden_dims,
            activation=train_cfg.activation,
        )
    else:
        pa_actor = RecurrentMaskedMLPActor(
            obs_dim=int(spec["pa_obs_dim"]),
            act_dim=int(spec["act_dims"]["PA"]),
            hidden_dims=train_cfg.hidden_dims,
            activation=train_cfg.activation,
        )

    ta_actor = RecurrentMaskedMLPActor(
        obs_dim=int(spec["ta_obs_dim"]),
        act_dim=int(spec["act_dims"]["TA"]),
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
    )
    aa_actor = RecurrentMaskedMLPActor(
        obs_dim=int(spec["aa_obs_dim"]),
        act_dim=int(spec["act_dims"]["AA"]),
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
    )
    return {"PA": pa_actor, "TA": ta_actor, "AA": aa_actor}


def build_recurrent_critic(
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
) -> RecurrentCentralizedCritic:
    """按动态 obs_spec 构建残差 GRU 集中式 Critic（支持 25/28 与扩展 29/32 维）。"""
    spec = resolve_obs_spec(train_cfg, env_cfg, obs_spec)
    base_dim = int(spec["global_state_dim"])
    state_dim = base_dim + 3 if train_cfg.critic_mode == "shared_onehot" else base_dim
    return RecurrentCentralizedCritic(
        state_dim=state_dim,
        critic_mode=train_cfg.critic_mode,
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
        use_popart=train_cfg.use_popart,
        popart_beta=train_cfg.popart_beta,
    )
