"""
[FILE_MANIFEST]
Algorithm       : Base-Stoch (Risk-Neutral Stochastic Finetune Baseline)
Role            : Phase 3 风险敏感递进对照第 1 档（支持随机扰动引擎与安全列扩展热启动）
Frozen/Reused   :
  - env/* (100% 只读物理内核)
  - env_wrappers/stochastic_engine.py, env_wrappers/omw_aec_env.py
  - algo/base_trainer.py, algo/mappo_unified_trainer.py, algo/async_buffer.py, algo/registry.py
  - utils/runtime_guard.py, utils/logger.py, utils/plotter.py
  - models/pa_network.py, models/mlp_actor.py, models/central_critic.py, models/recurrent_nets.py
Dedicated Files :
  - algo/base_stoch_trainer.py
Outputs         :
  - results/base_stoch*_{ts}/checkpoints/{latest.pt, best_tpc.pt}
  - results/base_stoch*_{ts}/logs/{train_metrics.csv, best_trace.json}
  - results/benchmark_raw.csv & results/benchmark_summary.csv (仅正式终评写入)
[/FILE_MANIFEST]

Phase 3 第 1 档风险中性基线（Base-Stoch）：挂载 StochasticOMWEnv，支持 Phase 2 -> Phase 3 安全列扩展热启动。
"""

from pathlib import Path
from typing import Any, Dict, Union

import torch

from algo.async_buffer import AGENTS
from algo.mappo_unified_trainer import UnifiedMAPPOPolicy, UnifiedMAPPOTrainer
from algo.registry import register_algo
from config.env_config import EnvConfig
from config.scenario_schema import ScenarioConfig
from env_wrappers.omw_aec_env import OMWAECEnv
from env_wrappers.stochastic_engine import make_omw_env
from models.recurrent_nets import safe_load_with_column_expansion


class BaseStochPolicy(UnifiedMAPPOPolicy):
    """支持安全列扩展热启动（TA 8->11, AA 8->9, Critic 25->29 / 28->32）的随机环境策略。"""

    def load_pretrained_with_expansion(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """从 Phase 2 检查点执行安全列扩展热启动，完整保留 PopArt 统计量。"""
        report: Dict[str, Any] = {}
        src_actors = payload.get("actors", {})
        for ag in AGENTS:
            if ag in src_actors:
                report[f"{ag}_actor"] = safe_load_with_column_expansion(
                    self.actors[ag], src_actors[ag], layout_mode="append"
                )
        if "critic" in payload:
            c_layout = (
                "insert_before_onehot"
                if self.train_cfg.critic_mode == "shared_onehot"
                else "append"
            )
            report["critic"] = safe_load_with_column_expansion(
                self.critic,
                payload["critic"],
                layout_mode=c_layout,
                onehot_tail_dim=3,
            )
        return report


class BaseStochTrainer(UnifiedMAPPOTrainer):
    """Phase 3 第 1 档风险中性训练器：接入 make_omw_env 随机扰动引擎与热启动微调。"""

    def build_env(
        self,
        scenario: ScenarioConfig,
        env_cfg: EnvConfig,
        perturbation: Any = None,
    ) -> Any:
        """经 make_omw_env 组装确定性透传或随机扰动环境并外套 OMWAECEnv。"""
        raw_env = make_omw_env(
            scenario=scenario,
            cfg=env_cfg,
            perturbation=perturbation,
            enable_transit_obs_ext=bool(self.train_cfg.enable_transit_obs_ext),
        )
        return OMWAECEnv(base_env=raw_env, obs_mode=self.train_cfg.obs_mode)

    def load_pretrained(self, path: Union[str, Path]) -> Dict[str, Any]:
        """激活 finetune_mode 并执行安全列扩展权重加载（保留 PopArt 统计量）。"""
        self.train_cfg.finetune_mode = True
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        report = self.policy.load_pretrained_with_expansion(payload)  # type: ignore[attr-defined]
        return {
            "pretrained_from": str(path),
            "source_episode": int(payload.get("episode", 0)),
            "source_best_eval_tpc": float(payload.get("best_eval_tpc", float("inf"))),
            "expansion_report": report,
        }


register_algo(
    name="base_stoch",
    trainer_cls=BaseStochTrainer,
    policy_cls=BaseStochPolicy,
    requires_joint_cache=False,
    paradigm="risk_sensitive",
    description="Phase 3 Tier-1 risk-neutral stochastic baseline with safe column-expansion warm-start.",
)
