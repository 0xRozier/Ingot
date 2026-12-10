"""Base interface for training strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StrategyResult:
    """Result of running a training strategy."""

    success: bool
    output_path: str | None = None
    train_kl: float | None = None
    holdout_kl: float | None = None
    codes_flipped: int | None = None
    gpu_hours: float = 0
    gpu_cost: float = 0
    metadata: dict = field(default_factory=dict)
    error: str | None = None


class BaseStrategy(ABC):
    """
    Interface for quantization optimization strategies.

    Each strategy takes a base GGUF (or previous delta) and produces
    an improved delta (safetensors with codes + scales).
    """

    name: str = "base"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    async def run(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        data_path: Path | None = None,
        prev_delta: Path | None = None,
        work_dir: Path | None = None,
    ) -> StrategyResult:
        """
        Run the strategy.

        Args:
            base_gguf: Path to the base GGUF model (king or genesis).
            teacher_dir: Path to the BF16 teacher model directory.
            data_path: Path to teacher training data (JSONL).
            prev_delta: Path to a previous delta safetensors to build on.
            work_dir: Working directory for intermediate files.

        Returns:
            StrategyResult with the output delta path and metrics.
        """
