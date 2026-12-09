"""统一策略抽象基类（含可选只读环境绑定钩子）与随机掩码基线策略。"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np


class BasePolicy(ABC):
    """启发式规则、元启发式解码器与 MARL 策略共享的抽象接口。"""

    @abstractmethod
    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> int:
        """根据局部观测与合法动作二值掩码选择离散动作。"""

    def reset_episode(self) -> None:
        """回合开始前的可选状态重置钩子。"""

    def bind_env(self, env: Any) -> None:
        """可选只读环境绑定钩子（供元启发式纯物理解码器与物理 FIFO 规则读取底层状态）。"""

    def save(self, path: Union[str, Path]) -> None:
        """保存策略参数或状态到磁盘。"""
        raise NotImplementedError(f"{self.__class__.__name__} does not support save().")

    def load(self, path: Union[str, Path]) -> None:
        """从磁盘加载策略参数或状态。"""
        raise NotImplementedError(f"{self.__class__.__name__} does not support load().")


class RandomMaskedPolicy(BasePolicy):
    """在合法动作掩码内均匀随机采样的基线策略。"""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> int:
        legal = np.flatnonzero(mask == 1)
        if len(legal) == 0:
            raise ValueError(f"No legal actions for {agent_id}: mask={mask}")
        return int(self.rng.choice(legal))
