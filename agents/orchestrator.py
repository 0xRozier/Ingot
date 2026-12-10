"""
Orchestrator Agent — central state machine that coordinates the pipeline.

Phases: SCOUT → DATA → TRAIN → EVAL → SUBMIT → WAIT
Chooses strategies based on experiment history, provisions GPU cloud,
and restarts the pipeline when the king changes.
"""

from __future__ import annotations

import asyncio
from enum import Enum
from typing import Any

from loguru import logger

from agents.base import BaseAgent, EventBus, Event
from agents.experiment_tracker import ExperimentTracker
from db.store import Store
from infra.gpu_provider import GpuProvider
from infra.cost_tracker import CostTracker


class Phase(Enum):
    SCOUT = "scout"
    DATA = "data"
    TRAIN = "train"
    EVAL = "eval"
    SUBMIT = "submit"
    WAIT = "wait"


class OrchestratorAgent(BaseAgent):
    name = "orchestrator"
    interval_s = 15

    def __init__(self, config: dict[str, Any], bus: EventBus, store: Store) -> None:
        super().__init__(config, bus, store)
        self._phase = Phase.SCOUT
        self._king_name: str | None = None
        self._king_kl: float | None = None
        self._current_experiment_id: int | None = None

        self.gpu_provider = GpuProvider(config)
        self.cost_tracker = CostTracker(config)

        # Subscribe to events from other agents
        self.bus.subscribe("king_changed", self._on_king_changed)
        self.bus.subscribe("data_ready", self._on_data_ready)
        self.bus.subscribe("training_complete", self._on_training_complete)
        self.bus.subscribe("submit_ready", self._on_submit_ready)
        self.bus.subscribe("submission_result", self._on_submission_result)

    def setup(self) -> None:
        state = self.load_state()
        self._phase = Phase(state.get("phase", "scout"))
        self._king_name = state.get("king_name")
        self._king_kl = state.get("king_kl")
        logger.info("Orchestrator starting in phase: {p}", p=self._phase.value)

    async def _on_king_changed(self, event: Event) -> None:
        new_king = event.data.get("king_name")
        new_kl = event.data.get("king_kl")

        if new_king != self._king_name:
            logger.info(
                "King changed: {old} -> {new} (KL: {kl})",
                old=self._king_name,
                new=new_king,
                kl=new_kl,
            )
            self._king_name = new_king
            self._king_kl = new_kl

            # Restart pipeline
            self._transition(Phase.DATA)

    async def _on_data_ready(self, event: Event) -> None:
        if self._phase == Phase.DATA:
            self._transition(Phase.TRAIN)

    async def _on_training_complete(self, event: Event) -> None:
        self._current_experiment_id = event.data.get("experiment_id")
        success = event.data.get("success", True)

        if success:
            self._transition(Phase.EVAL)
        else:
            logger.warning("Training failed, returning to SCOUT")
            self._transition(Phase.SCOUT)

    async def _on_submit_ready(self, event: Event) -> None:
        if self._phase == Phase.EVAL:
            self._transition(Phase.SUBMIT)

    async def _on_submission_result(self, event: Event) -> None:
        status = event.data.get("status")
        if status in ("submitted", "won"):
            self._transition(Phase.WAIT)
        else:
            logger.warning("Submission failed/lost, returning to SCOUT")
            self._transition(Phase.SCOUT)

    async def run_once(self) -> None:
        """State machine tick."""
        if self._phase == Phase.SCOUT:
            # Scout agent runs independently; we just wait for king_changed
            pass

        elif self._phase == Phase.DATA:
            # Data agent runs independently after king_changed
            pass

        elif self._phase == Phase.TRAIN:
            # Trainer agent runs independently after data_ready
            # Optionally provision GPU
            if self.gpu_provider.auto_provision and not self.gpu_provider.active_instances():
                gpu_cfg = self.config.get("gpu", {})
                max_gpus = gpu_cfg.get("max_gpus", 8)
                gpu_type = gpu_cfg.get("gpu_type", "A100_80G")

                if self.cost_tracker.can_afford(gpu_type, max_gpus, hours=8):
                    logger.info("Provisioning {n}x {t} GPUs", n=max_gpus, t=gpu_type)
                    instance = await self.gpu_provider.provision(
                        gpu_count=max_gpus,
                        name=f"ingot-train-{self._current_experiment_id or 0}",
                    )
                    if instance:
                        logger.info("GPU instance ready: {id}", id=instance.id)

        elif self._phase == Phase.EVAL:
            # Evaluator runs independently after training_complete
            pass

        elif self._phase == Phase.SUBMIT:
            # Submitter runs independently after submit_ready
            pass

        elif self._phase == Phase.WAIT:
            # Wait for king to change, then restart
            # Terminate GPU instances to save cost
            for instance in self.gpu_provider.active_instances():
                logger.info("Terminating idle GPU instance: {id}", id=instance.id)
                await self.gpu_provider.terminate(instance)

    def _transition(self, new_phase: Phase) -> None:
        logger.info("Phase transition: {old} → {new}", old=self._phase.value, new=new_phase.value)
        self._phase = new_phase
        self.save_state({
            "phase": new_phase.value,
            "king_name": self._king_name,
            "king_kl": self._king_kl,
        })
