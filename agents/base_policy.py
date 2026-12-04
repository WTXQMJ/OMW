"""Unified abstract policy interface and random masked baseline."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Union

import numpy as np


class BasePolicy(ABC):
    """Abstract base class shared by heuristics, RL policies, and future baselines."""

    @abstractmethod
    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """Select a legal discrete action given local observation and binary mask."""

    def reset_episode(self) -> None:
        """Optional hook called at the beginning of each evaluation/training episode."""

    def save(self, path: Union[str, Path]) -> None:
        """Save policy parameters or state to disk."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support save().")

    def load(self, path: Union[str, Path]) -> None:
        """Load policy parameters or state from disk."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support load().")


class RandomMaskedPolicy(BasePolicy):
    """Uniform random sampling over legal masked actions."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(
        self,
        agent_id: str,
        obs: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        legal = np.flatnonzero(mask == 1)
        if len(legal) == 0:
            raise ValueError(f"No legal actions for {agent_id}: mask={mask}")
        return int(self.rng.choice(legal))
