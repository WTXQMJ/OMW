"""正交随机扰动配置模型（PerturbationConfig）与 JSON 读写工具（Scenario × Perturbation 解耦）。"""

import json
from pathlib import Path
from typing import Dict, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PerturbationConfig(BaseModel):
    """三方独立质检、在途交通时延波动与 Mode B 随机外部订单的正交扰动参数模型。"""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(default="det", min_length=1)
    description: str = Field(default="")

    # 1. 三方独立质检报废率与单件返工熔断上限
    p_qc_pa: float = Field(default=0.0, ge=0.0, le=0.5)
    p_qc_ta: float = Field(default=0.0, ge=0.0, le=0.5)
    p_qc_aa: float = Field(default=0.0, ge=0.0, le=0.5)
    max_rework_per_item: int = Field(default=3, ge=0, le=20)

    # 2. 在途交通时延波动（对数正态 / 截断正态 + 偶发拥堵长尾）
    t_transit_mean: Optional[float] = Field(default=None, ge=0.0)
    t_transit_std: float = Field(default=0.0, ge=0.0)
    transit_dist: Literal["lognormal", "truncnorm"] = Field(default="lognormal")
    congestion_prob: float = Field(default=0.0, ge=0.0, le=0.5)
    congestion_delay_mean: float = Field(default=0.0, ge=0.0)
    congestion_delay_std: float = Field(default=0.0, ge=0.0)
    t_transit_max_mult: float = Field(default=4.0, ge=1.0)

    # 3. Mode B 随机外部订单（开启时观测端 next_ext_window_dt 恒置 1.0 防剧透）
    ext_order_stochastic: bool = Field(default=False)
    ext_arrival_rate: float = Field(default=0.0, ge=0.0)
    ext_duration_mean: float = Field(default=0.0, ge=0.0)
    ext_duration_std: float = Field(default=0.0, ge=0.0)
    ext_max_windows_per_bed: int = Field(default=6, ge=0)

    @model_validator(mode="after")
    def _validate_consistency(self) -> "PerturbationConfig":
        """校验随机外单与拥堵长尾参数的内部一致性。"""
        if self.ext_order_stochastic and self.ext_arrival_rate > 0.0:
            if self.ext_duration_mean <= 0.0:
                raise ValueError(
                    "ext_order_stochastic=True 且 ext_arrival_rate>0 时 ext_duration_mean 必须大于 0"
                )
        return self

    @property
    def has_qc(self) -> bool:
        """是否启用任意一方的随机质检报废。"""
        return (self.p_qc_pa > 0.0) or (self.p_qc_ta > 0.0) or (self.p_qc_aa > 0.0)

    @property
    def has_transit_stoch(self) -> bool:
        """是否启用在途交通随机时延或偶发拥堵长尾。"""
        return (self.t_transit_std > 0.0) or (
            self.congestion_prob > 0.0 and self.congestion_delay_mean > 0.0
        )

    @property
    def is_deterministic(self) -> bool:
        """判定是否为全确定性基线（True 时 make_omw_env 直接 100% 透传原冻结 OMWEnv）。"""
        return (
            (not self.has_qc)
            and (not self.has_transit_stoch)
            and (not self.ext_order_stochastic)
            and (self.t_transit_mean is None or self.t_transit_mean == 0.0)
        )


def load_perturbation_json(path: Union[str, Path]) -> PerturbationConfig:
    """从指定 JSON 文件加载并校验 PerturbationConfig。"""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Perturbation JSON not found: {src}")
    with src.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return PerturbationConfig.model_validate(data)


def save_perturbation_json(
    cfg: PerturbationConfig, path: Union[str, Path]
) -> Path:
    """将 PerturbationConfig 序列化为格式化 UTF-8 JSON 文件。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        json.dump(cfg.model_dump(), f, indent=2, ensure_ascii=False)
    return dst


def build_default_perturbations() -> Dict[str, PerturbationConfig]:
    """构造论文 Phase 3 标准 6 档正交扰动配置字典。"""
    return {
        "det": PerturbationConfig(
            name="det",
            description="全确定性基线：三方质检失效率=0、交通确定、外单确定（100% 透传原冻结 OMWEnv）。",
        ),
        "qc_only": PerturbationConfig(
            name="qc_only",
            description="纯三方独立质检失效（p_qc_pa=0.05, p_qc_ta=0.02, p_qc_aa=0.02），其余确定。",
            p_qc_pa=0.05,
            p_qc_ta=0.02,
            p_qc_aa=0.02,
            max_rework_per_item=3,
        ),
        "qc_upstream_slack": PerturbationConfig(
            name="qc_upstream_slack",
            description="上游偷懒漏检对照工况（p_qc_pa=0.01, p_qc_ta=0.02, p_qc_aa=0.06），量化下游工地爆雷代价。",
            p_qc_pa=0.01,
            p_qc_ta=0.02,
            p_qc_aa=0.06,
            max_rework_per_item=3,
        ),
        "transit_ext_only": PerturbationConfig(
            name="transit_ext_only",
            description="纯交通时延波动（含偶发拥堵长尾）+ Mode B 随机外部订单，三方质检失效率=0。",
            t_transit_mean=2.0,
            t_transit_std=0.6,
            transit_dist="lognormal",
            congestion_prob=0.10,
            congestion_delay_mean=3.0,
            congestion_delay_std=1.0,
            ext_order_stochastic=True,
            ext_arrival_rate=0.004,
            ext_duration_mean=12.0,
            ext_duration_std=3.0,
            ext_max_windows_per_bed=6,
        ),
        "full_stochastic_mild": PerturbationConfig(
            name="full_stochastic_mild",
            description="中度全扰动：三方质检 + 交通波动 + Mode B 随机外单全开。",
            p_qc_pa=0.03,
            p_qc_ta=0.015,
            p_qc_aa=0.015,
            max_rework_per_item=3,
            t_transit_mean=2.0,
            t_transit_std=0.5,
            transit_dist="lognormal",
            congestion_prob=0.08,
            congestion_delay_mean=2.5,
            congestion_delay_std=0.8,
            ext_order_stochastic=True,
            ext_arrival_rate=0.003,
            ext_duration_mean=10.0,
            ext_duration_std=2.5,
            ext_max_windows_per_bed=6,
        ),
        "full_stochastic_severe": PerturbationConfig(
            name="full_stochastic_severe",
            description="重度全扰动：高三方质检报废率 + 高方差拥堵长尾 + 高频 Mode B 随机外单。",
            p_qc_pa=0.06,
            p_qc_ta=0.03,
            p_qc_aa=0.03,
            max_rework_per_item=3,
            t_transit_mean=3.0,
            t_transit_std=1.0,
            transit_dist="lognormal",
            congestion_prob=0.15,
            congestion_delay_mean=4.5,
            congestion_delay_std=1.5,
            ext_order_stochastic=True,
            ext_arrival_rate=0.006,
            ext_duration_mean=16.0,
            ext_duration_std=4.0,
            ext_max_windows_per_bed=8,
        ),
    }
