"""MARL 算法注册中心：统一管理算法类、策略类、JointCache 需求与检查点工厂加载。"""

from dataclasses import dataclass
import importlib
import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch

from agents.base_policy import BasePolicy
from config.env_config import EnvConfig
from config.train_config import TrainConfig


@dataclass(frozen=True)
class AlgoSpec:
    """单个已注册 MARL 算法的元信息条目。"""

    name: str
    trainer_cls: Type[Any]
    policy_cls: Type[Any]
    requires_joint_cache: bool = False
    paradigm: str = "on_policy"  # "on_policy" | "off_policy" | "risk_sensitive"
    description: str = ""


_ALGO_REGISTRY: Dict[str, AlgoSpec] = {}
_BUILTINS_DISCOVERED: bool = False

# 内置算法模块懒发现表：后续 Phase 2A/2B/3 模块落地后自动完成注册，无需侵入修改本文件
_BUILTIN_MODULE_NAMES: Tuple[str, ...] = (
    "algo.mappo_unified_trainer",
    "algo.ippo_trainer",
    "algo.happo_trainer",
    "algo.masac_trainer",
    "algo.matd3_trainer",
    "algo.qmix_trainer",
    "algo.base_stoch_trainer",
    "algo.recurrent_trainer",
    "algo.cvar_lagrangian_trainer",
)


def _normalize_name(name: str) -> str:
    """规范化算法名称（去空白并小写）。"""
    return name.strip().lower()


def register_algo(
    name: str,
    trainer_cls: Type[Any],
    policy_cls: Type[Any],
    requires_joint_cache: bool = False,
    paradigm: str = "on_policy",
    description: str = "",
) -> AlgoSpec:
    """向全局注册表登记一个 MARL 算法及其对应策略类。"""
    key = _normalize_name(name)
    if not key:
        raise ValueError("Algorithm name must be non-empty.")
    spec = AlgoSpec(
        name=key,
        trainer_cls=trainer_cls,
        policy_cls=policy_cls,
        requires_joint_cache=bool(requires_joint_cache),
        paradigm=paradigm,
        description=description,
    )
    _ALGO_REGISTRY[key] = spec
    return spec


def _ensure_builtin_algos_loaded() -> None:
    """按需发现并加载当前仓库中已存在的内置算法模块（缺席模块静默跳过）。"""
    global _BUILTINS_DISCOVERED
    if _BUILTINS_DISCOVERED:
        return
    _BUILTINS_DISCOVERED = True

    # 始终保留冻结参考期 MAPPO（mappo_legacy）供回归与对照加载
    if "mappo_legacy" not in _ALGO_REGISTRY:
        from algo.mappo_trainer import MAPPOPolicy, MAPPOTrainer

        register_algo(
            name="mappo_legacy",
            trainer_cls=MAPPOTrainer,
            policy_cls=MAPPOPolicy,
            requires_joint_cache=False,
            paradigm="on_policy",
            description="Phase 1B Gate-M frozen reference MAPPO trainer.",
        )

    for mod_name in _BUILTIN_MODULE_NAMES:
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            # 仅跳过目标算法模块尚未实现的预期缺席，避免吞掉真实依赖错误
            if exc.name == mod_name or (exc.name and mod_name.startswith(exc.name)):
                continue
            raise


def list_algos() -> List[str]:
    """返回所有已注册且可用的 MARL 算法名称列表。"""
    _ensure_builtin_algos_loaded()
    return sorted(_ALGO_REGISTRY.keys())


def get_algo_spec(name: str) -> AlgoSpec:
    """按名称检索算法元信息，未注册时抛出清晰错误。"""
    _ensure_builtin_algos_loaded()
    key = _normalize_name(name)
    if key not in _ALGO_REGISTRY:
        available = ", ".join(sorted(_ALGO_REGISTRY.keys()))
        raise KeyError(f"Unknown MARL algorithm '{name}'. Available: [{available}]")
    return _ALGO_REGISTRY[key]


def requires_joint_cache(name: str) -> bool:
    """查询指定算法是否要求外包 JointActionCacheWrapper。"""
    return get_algo_spec(name).requires_joint_cache


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    """判断可调用对象签名是否接受指定关键字参数或 **kwargs。"""
    sig = inspect.signature(fn)
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def create_trainer(
    name: str,
    env_cfg: EnvConfig,
    train_cfg: TrainConfig,
    obs_spec: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> Any:
    """按算法注册名工厂化构建 (policy, trainer) 并返回 trainer 实例。"""
    spec = get_algo_spec(name)
    policy_kwargs: Dict[str, Any] = {"device": device}
    if obs_spec is not None and _accepts_kwarg(spec.policy_cls.__init__, "obs_spec"):
        policy_kwargs["obs_spec"] = obs_spec
    policy = spec.policy_cls(env_cfg=env_cfg, train_cfg=train_cfg, **policy_kwargs)

    trainer_kwargs: Dict[str, Any] = dict(kwargs)
    if obs_spec is not None and _accepts_kwarg(spec.trainer_cls.__init__, "obs_spec"):
        trainer_kwargs["obs_spec"] = obs_spec
    return spec.trainer_cls(
        policy=policy, train_cfg=train_cfg, env_cfg=env_cfg, **trainer_kwargs
    )


def load_policy(
    name: str,
    ckpt_path: Union[str, Path],
    env_cfg: Optional[EnvConfig] = None,
    train_cfg: Optional[TrainConfig] = None,
    obs_spec: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> BasePolicy:
    """按算法注册名与检查点路径恢复对应的可推理 BasePolicy 实例。"""
    spec = get_algo_spec(name)
    from_ckpt = getattr(spec.policy_cls, "from_checkpoint", None)
    if callable(from_ckpt):
        load_kwargs: Dict[str, Any] = {
            "env_cfg": env_cfg,
            "train_cfg": train_cfg,
            "device": device,
        }
        if obs_spec is not None and _accepts_kwarg(from_ckpt, "obs_spec"):
            load_kwargs["obs_spec"] = obs_spec
        return from_ckpt(Path(ckpt_path), **load_kwargs)

    # 回退路径：无 from_checkpoint 类方法时构造默认策略并调用 load()
    resolved_env_cfg = env_cfg if env_cfg is not None else EnvConfig()
    resolved_train_cfg = train_cfg if train_cfg is not None else TrainConfig()
    policy_kwargs: Dict[str, Any] = {"device": device}
    if obs_spec is not None and _accepts_kwarg(spec.policy_cls.__init__, "obs_spec"):
        policy_kwargs["obs_spec"] = obs_spec
    policy = spec.policy_cls(
        env_cfg=resolved_env_cfg, train_cfg=resolved_train_cfg, **policy_kwargs
    )
    policy.load(Path(ckpt_path))
    return policy
