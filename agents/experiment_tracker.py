"""
Experiment Tracker Agent — logs experiments and suggests next moves.

Analyzes historical results to identify which strategies work best
and when diminishing returns set in.
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from agents.base import BaseAgent, EventBus, Event
from db.store import Store, Experiment


class ExperimentTracker(BaseAgent):
    name = "experiment_tracker"
    interval_s = 120.0  # analyze every 2 minutes

    def __init__(self, config: dict[str, Any], bus: EventBus, store: Store) -> None:
        super().__init__(config, bus, store)
        self.bus.subscribe("training_complete", self._on_training_complete)
        self.bus.subscribe("submission_result", self._on_submission_result)

    async def _on_training_complete(self, event: Event) -> None:
        exp_id = event.data.get("experiment_id")
        if exp_id is None:
            return
        exp = self.store.get_experiment(exp_id)
        if exp:
            logger.info(
                "Experiment #{id} ({strat}) finished: smoke_kl={kl}, codes_flipped={f}",
                id=exp.id,
                strat=exp.strategy,
                kl=exp.smoke_kl,
                f=exp.codes_flipped,
            )

    async def _on_submission_result(self, event: Event) -> None:
        sub_id = event.data.get("submission_id")
        status = event.data.get("status")
        logger.info("Submission #{id} result: {s}", id=sub_id, s=status)

    async def run_once(self) -> None:
        # Periodically analyze recent experiments
        analysis = self.analyze()
        if analysis:
            self.save_state({"latest_analysis": analysis})

    def analyze(self) -> dict:
        """Analyze completed experiments to find patterns."""
        completed = self.store.list_experiments(status="completed", limit=100)
        if not completed:
            return {}

        # Group by strategy
        by_strategy: dict[str, list[Experiment]] = {}
        for exp in completed:
            by_strategy.setdefault(exp.strategy, []).append(exp)

        analysis: dict[str, Any] = {}
        for strategy, exps in by_strategy.items():
            kls = [e.smoke_kl for e in exps if e.smoke_kl is not None]
            costs = [e.gpu_cost for e in exps if e.gpu_cost > 0]
            analysis[strategy] = {
                "count": len(exps),
                "best_kl": min(kls) if kls else None,
                "mean_kl": sum(kls) / len(kls) if kls else None,
                "total_cost": sum(costs),
                "mean_cost": sum(costs) / len(costs) if costs else 0,
            }

        return analysis

    def suggest_next(self, king_kl: float) -> dict:
        """Suggest the next strategy to try based on history."""
        analysis = self.analyze()
        pipeline = self.config.get("strategy_pipeline", [])
        strategies_cfg = self.config.get("strategies", {})

        # If no history, follow the default pipeline
        if not analysis:
            return {
                "strategy": pipeline[0] if pipeline else "scale_optim",
                "reason": "no_history",
            }

        # Find the strategy with the best KL improvement per cost
        best_efficiency: float = 0
        best_strategy: str = pipeline[0] if pipeline else "scale_optim"
        best_reason = "default"

        for strat, stats in analysis.items():
            if stats["best_kl"] is not None and stats["total_cost"] > 0:
                improvement = king_kl - stats["best_kl"]
                if improvement > 0:
                    efficiency = improvement / stats["total_cost"]
                    if efficiency > best_efficiency:
                        best_efficiency = efficiency
                        best_strategy = strat
                        best_reason = f"best_kl_per_cost ({efficiency:.4f})"

        # Check for diminishing returns: if last 3 runs of same strategy
        # showed < 1% improvement each, suggest moving to next
        for strat, stats in analysis.items():
            if stats["count"] >= 3 and strat == best_strategy:
                recent = self.store.list_experiments(strategy=strat, limit=3)
                recent_kls = [e.smoke_kl for e in recent if e.smoke_kl is not None]
                if len(recent_kls) >= 2:
                    improvements = [
                        (recent_kls[i + 1] - recent_kls[i]) / recent_kls[i + 1]
                        for i in range(len(recent_kls) - 1)
                        if recent_kls[i + 1] > 0
                    ]
                    if improvements and all(abs(imp) < 0.01 for imp in improvements):
                        # Diminishing returns, try next in pipeline
                        idx = pipeline.index(strat) if strat in pipeline else -1
                        if idx >= 0 and idx + 1 < len(pipeline):
                            best_strategy = pipeline[idx + 1]
                            best_reason = "diminishing_returns"

        return {
            "strategy": best_strategy,
            "reason": best_reason,
            "analysis": analysis,
        }
