"""
Composite Strategy — chains multiple strategies sequentially.

Default pipeline: scale_optim → greedy_codes → scale_optim → layerwise_kd → scale_optim

Each strategy receives the previous strategy's output delta as input,
allowing incremental refinement.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from loguru import logger

from strategies.base import BaseStrategy, StrategyResult
from strategies.scale_optim import ScaleOptimStrategy
from strategies.greedy_codes import GreedyCodesStrategy
from strategies.layerwise_kd import LayerwiseKDStrategy
from strategies.gradient_train import GradientTrainStrategy

STRATEGY_CLASSES: dict[str, type[BaseStrategy]] = {
    "scale_optim": ScaleOptimStrategy,
    "greedy_codes": GreedyCodesStrategy,
    "layerwise_kd": LayerwiseKDStrategy,
    "gradient_train": GradientTrainStrategy,
}


class CompositeStrategy(BaseStrategy):
    name = "composite"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        pipeline_names = config.get("strategy_pipeline", [
            "scale_optim",
            "greedy_codes",
            "scale_optim",
            "layerwise_kd",
            "scale_optim",
        ])
        self.strategies: list[BaseStrategy] = []
        for name in pipeline_names:
            cls = STRATEGY_CLASSES.get(name)
            if cls is None:
                logger.warning("Unknown strategy {n}, skipping", n=name)
                continue
            self.strategies.append(cls(config))

    async def run(
        self,
        base_gguf: Path,
        teacher_dir: Path,
        data_path: Path | None = None,
        prev_delta: Path | None = None,
        work_dir: Path | None = None,
    ) -> StrategyResult:
        work_dir = work_dir or Path("work/composite")
        work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        current_delta = prev_delta
        total_flips = 0
        total_gpu_hours = 0.0
        total_gpu_cost = 0.0
        last_result: StrategyResult | None = None

        for i, strategy in enumerate(self.strategies):
            step_dir = work_dir / f"step_{i}_{strategy.name}"
            step_dir.mkdir(parents=True, exist_ok=True)

            logger.info(
                "Composite step {i}/{n}: running {s}",
                i=i + 1, n=len(self.strategies), s=strategy.name,
            )

            result = await strategy.run(
                base_gguf=base_gguf,
                teacher_dir=teacher_dir,
                data_path=data_path,
                prev_delta=current_delta,
                work_dir=step_dir,
            )

            if not result.success:
                logger.error(
                    "Strategy {s} failed: {e}",
                    s=strategy.name, e=result.error,
                )
                # Return partial results
                return StrategyResult(
                    success=False,
                    output_path=str(current_delta) if current_delta else None,
                    codes_flipped=total_flips,
                    gpu_hours=total_gpu_hours,
                    gpu_cost=total_gpu_cost,
                    error=f"Step {i} ({strategy.name}) failed: {result.error}",
                )

            # Chain: this delta becomes input for next strategy
            if result.output_path:
                current_delta = Path(result.output_path)
            total_flips += result.codes_flipped or 0
            total_gpu_hours += result.gpu_hours
            total_gpu_cost += result.gpu_cost
            last_result = result

            logger.info(
                "Step {i} done: flips={f}, kl={kl}",
                i=i + 1,
                f=result.codes_flipped,
                kl=result.holdout_kl or result.train_kl or "N/A",
            )

        elapsed = time.monotonic() - t0
        return StrategyResult(
            success=True,
            output_path=str(current_delta) if current_delta else None,
            train_kl=last_result.train_kl if last_result else None,
            holdout_kl=last_result.holdout_kl if last_result else None,
            codes_flipped=total_flips,
            gpu_hours=total_gpu_hours or elapsed / 3600,
            gpu_cost=total_gpu_cost,
            metadata={
                "steps_completed": len(self.strategies),
                "pipeline": [s.name for s in self.strategies],
            },
        )
