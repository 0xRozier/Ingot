"""
Trainer Agent — dispatches to training strategies.

Receives ``data_ready`` events and runs the configured strategy pipeline.
Each strategy takes the previous strategy's delta as input (chaining).
Exports a delta (safetensors) or packed GGUF.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from loguru import logger

from agents.base import BaseAgent, EventBus, Event
from db.store import Store
from strategies.base import BaseStrategy, StrategyResult
from strategies.composite import CompositeStrategy, STRATEGY_CLASSES


class TrainerAgent(BaseAgent):
    name = "trainer"
    interval_s = 30

    def __init__(self, config: dict[str, Any], bus: EventBus, store: Store) -> None:
        super().__init__(config, bus, store)
        self.bus.subscribe("data_ready", self._on_data_ready)
        self.bus.subscribe("run_strategy", self._on_run_strategy)
        self._pending_jobs: list[dict] = []
        paths = config.get("paths", {})
        self._models_dir = Path(paths.get("models_dir", "models"))
        self._checkpoints_dir = Path(paths.get("checkpoints_dir", "checkpoints"))
        self._ingot_repo = Path(paths.get("ingot_repo", "ingot"))

    async def _on_data_ready(self, event: Event) -> None:
        self._pending_jobs.append({
            "type": "composite",
            "data_path": event.data.get("data_path"),
            "king_name": event.data.get("king_name"),
            "domain_kls": event.data.get("domain_kls", {}),
            "weak_spots": event.data.get("weak_spots", []),
        })

    async def _on_run_strategy(self, event: Event) -> None:
        self._pending_jobs.append({
            "type": "single",
            "strategy": event.data.get("strategy"),
            "data_path": event.data.get("data_path"),
            "base_gguf": event.data.get("base_gguf"),
            "prev_delta": event.data.get("prev_delta"),
        })

    async def run_once(self) -> None:
        if not self._pending_jobs:
            return

        job = self._pending_jobs.pop(0)
        logger.info("Trainer starting job: {t}", t=job.get("type"))

        try:
            if job["type"] == "composite":
                await self._run_composite(job)
            elif job["type"] == "single":
                await self._run_single(job)
        except Exception:
            logger.exception("Trainer job failed")

    async def _run_composite(self, job: dict) -> None:
        """Run the full composite strategy pipeline."""
        data_path = Path(job["data_path"]) if job.get("data_path") else None
        king_name = job.get("king_name", "unknown")

        # Find the base GGUF (genesis or current king)
        base_gguf = self._find_base_gguf()
        if base_gguf is None:
            logger.error("No base GGUF found")
            return

        # Find the teacher model
        teacher_dir = self._find_teacher_dir()
        if teacher_dir is None:
            logger.error("No teacher model directory found")
            return

        # Create experiment record
        exp_id = self.store.create_experiment(
            strategy="composite",
            config={"king": king_name, "pipeline": self.config.get("strategy_pipeline", [])},
            base_gguf=str(base_gguf),
        )

        work_dir = self._checkpoints_dir / f"exp_{exp_id}"
        work_dir.mkdir(parents=True, exist_ok=True)

        strategy = CompositeStrategy(self.config)
        t0 = time.monotonic()

        result = await strategy.run(
            base_gguf=base_gguf,
            teacher_dir=teacher_dir,
            data_path=data_path,
            work_dir=work_dir,
        )

        elapsed = time.monotonic() - t0

        # Update experiment
        self.store.update_experiment(
            exp_id,
            status="completed" if result.success else "failed",
            output_path=result.output_path,
            train_kl=result.train_kl,
            holdout_kl=result.holdout_kl,
            codes_flipped=result.codes_flipped,
            gpu_hours=result.gpu_hours or elapsed / 3600,
            gpu_cost=result.gpu_cost,
            finished_at="datetime('now')",
        )

        if result.success and result.output_path:
            # Pack delta into GGUF
            packed_path = await self._pack_delta(base_gguf, result.output_path, work_dir)

            self.emit(
                "training_complete",
                experiment_id=exp_id,
                output_path=packed_path or result.output_path,
                delta_path=result.output_path,
                smoke_kl=result.holdout_kl,
                codes_flipped=result.codes_flipped,
            )
        else:
            self.emit(
                "training_complete",
                experiment_id=exp_id,
                success=False,
                error=result.error,
            )

    async def _run_single(self, job: dict) -> None:
        """Run a single strategy."""
        strategy_name = job.get("strategy", "scale_optim")
        cls = STRATEGY_CLASSES.get(strategy_name)
        if cls is None:
            logger.error("Unknown strategy: {s}", s=strategy_name)
            return

        base_gguf = Path(job["base_gguf"]) if job.get("base_gguf") else self._find_base_gguf()
        if base_gguf is None:
            logger.error("No base GGUF found")
            return

        teacher_dir = self._find_teacher_dir()
        data_path = Path(job["data_path"]) if job.get("data_path") else None
        prev_delta = Path(job["prev_delta"]) if job.get("prev_delta") else None

        exp_id = self.store.create_experiment(
            strategy=strategy_name,
            base_gguf=str(base_gguf),
        )
        work_dir = self._checkpoints_dir / f"exp_{exp_id}"
        work_dir.mkdir(parents=True, exist_ok=True)

        strategy = cls(self.config)
        result = await strategy.run(
            base_gguf=base_gguf,
            teacher_dir=teacher_dir,
            data_path=data_path,
            prev_delta=prev_delta,
            work_dir=work_dir,
        )

        self.store.update_experiment(
            exp_id,
            status="completed" if result.success else "failed",
            output_path=result.output_path,
            train_kl=result.train_kl,
            holdout_kl=result.holdout_kl,
            codes_flipped=result.codes_flipped,
            gpu_hours=result.gpu_hours,
        )

        self.emit(
            "training_complete",
            experiment_id=exp_id,
            output_path=result.output_path,
            success=result.success,
        )

    async def _pack_delta(self, base_gguf: Path, delta_path: str, work_dir: Path) -> str | None:
        """Pack a safetensors delta back into a GGUF file."""
        try:
            sys.path.insert(0, str(self._ingot_repo))
            from safetensors.torch import load_file
            from miner.ternary.pack import pack

            delta = load_file(delta_path)
            out_gguf = work_dir / "output.gguf"

            teacher_dir = self._find_teacher_dir()
            text_config = None
            if teacher_dir:
                import json
                cfg_path = teacher_dir / "config.json"
                if cfg_path.exists():
                    with open(cfg_path) as f:
                        text_config = type("C", (), json.load(f))()

            n = pack(base_gguf, delta, out_gguf, text_config)
            logger.info("Packed {n} tensors into {p}", n=n, p=out_gguf)
            return str(out_gguf)

        except Exception:
            logger.exception("Failed to pack delta")
            return None

    def _find_base_gguf(self) -> Path | None:
        """Find the base GGUF model (genesis or downloaded king)."""
        # Check common locations
        for pattern in ["*.gguf", "genesis*.gguf", "king*.gguf"]:
            matches = list(self._models_dir.glob(pattern))
            if matches:
                return matches[0]
        # Check ingot repo models
        for pattern in ["*.gguf"]:
            matches = list((self._ingot_repo / "models").glob(pattern)) if (self._ingot_repo / "models").exists() else []
            if matches:
                return matches[0]
        return None

    def _find_teacher_dir(self) -> Path | None:
        """Find the teacher model directory."""
        candidates = [
            self._models_dir / "teacher",
            self._models_dir / "Qwen3.5-9B",
            Path.home() / ".cache" / "huggingface" / "hub",
        ]
        for c in candidates:
            if c.exists() and any(c.glob("*.safetensors")):
                return c
        return None
