"""
Cost Tracker — monitors GPU spending and enforces budgets.
"""

from __future__ import annotations

import time
from typing import Any

from loguru import logger

from infra.gpu_provider import GpuInstance, GpuProvider


class CostTracker:
    """Tracks GPU costs and enforces spending limits."""

    # Approximate hourly rates (USD) — updated from provider APIs when possible
    HOURLY_RATES = {
        "A100_40G": 1.10,
        "A100_80G": 1.65,
        "H100": 3.50,
    }

    def __init__(self, config: dict[str, Any]) -> None:
        gpu_cfg = config.get("gpu", {})
        self.max_hourly_cost = gpu_cfg.get("max_hourly_cost", 20.0)
        self.max_daily_budget = gpu_cfg.get("max_daily_budget", 200.0)
        self._session_costs: list[dict] = []

    def estimate_hourly(self, gpu_type: str, gpu_count: int) -> float:
        per_gpu = self.HOURLY_RATES.get(gpu_type, 2.0)
        return per_gpu * gpu_count

    def record_usage(
        self,
        instance_id: str,
        gpu_type: str,
        gpu_count: int,
        hours: float,
        experiment_id: int | None = None,
    ) -> float:
        """Record GPU usage and return the cost."""
        cost = self.estimate_hourly(gpu_type, gpu_count) * hours
        self._session_costs.append({
            "instance_id": instance_id,
            "gpu_type": gpu_type,
            "gpu_count": gpu_count,
            "hours": hours,
            "cost": cost,
            "experiment_id": experiment_id,
            "timestamp": time.time(),
        })
        return cost

    def session_total(self) -> float:
        return sum(c["cost"] for c in self._session_costs)

    def daily_total(self) -> float:
        cutoff = time.time() - 86400
        return sum(c["cost"] for c in self._session_costs if c["timestamp"] > cutoff)

    def can_afford(self, gpu_type: str, gpu_count: int, hours: float) -> bool:
        """Check if we can afford this usage within budget."""
        estimated = self.estimate_hourly(gpu_type, gpu_count) * hours
        if self.daily_total() + estimated > self.max_daily_budget:
            logger.warning(
                "Budget exceeded: daily={d:.2f} + estimated={e:.2f} > limit={l:.2f}",
                d=self.daily_total(), e=estimated, l=self.max_daily_budget,
            )
            return False
        return True

    def summary(self) -> dict:
        return {
            "session_total": self.session_total(),
            "daily_total": self.daily_total(),
            "max_daily_budget": self.max_daily_budget,
            "entries": len(self._session_costs),
        }
