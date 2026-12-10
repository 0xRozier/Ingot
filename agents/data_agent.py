"""
Data Agent — prepares training data using the upstream toolkit.

1. Draws samples from the eval corpus (miner.ternary.teacher_data --draw)
2. Runs teacher inference to generate answers (requires vLLM on GPU)
3. Weights data by king's per-domain weaknesses:
   weight[d] = eval_share[d] * (king_kl[d] / mean_kl)^0.5
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from agents.base import BaseAgent, EventBus, Event
from db.store import Store


class DataAgent(BaseAgent):
    name = "data_agent"
    interval_s = 3600  # only runs on demand via events

    def __init__(self, config: dict[str, Any], bus: EventBus, store: Store) -> None:
        super().__init__(config, bus, store)
        self.bus.subscribe("king_changed", self._on_king_changed)
        self._pending_request: dict | None = None
        target = config.get("target", {})
        self._family = target.get("family", "qwen35_9b")
        paths = config.get("paths", {})
        self._data_dir = Path(paths.get("data_dir", "data"))
        self._ingot_repo = Path(paths.get("ingot_repo", "ingot"))
        strat_cfg = config.get("strategies", {}).get("gradient_train", {})
        self._num_draws = strat_cfg.get("num_draws", 5)

    async def _on_king_changed(self, event: Event) -> None:
        self._pending_request = event.data
        logger.info("Data preparation requested (king: {k})", k=event.data.get("king_name"))

    async def run_once(self) -> None:
        if self._pending_request is None:
            return

        request = self._pending_request
        self._pending_request = None

        king_name = request.get("king_name", "unknown")
        domain_kls = request.get("domain_kls", {})
        weak_spots = request.get("weak_spots", [])

        try:
            data_path = await self._prepare_data(king_name, domain_kls)
            if data_path:
                self.emit(
                    "data_ready",
                    data_path=str(data_path),
                    king_name=king_name,
                    domain_kls=domain_kls,
                    weak_spots=weak_spots,
                )
        except Exception:
            logger.exception("Data preparation failed")

    async def _prepare_data(self, king_name: str, domain_kls: dict) -> Path | None:
        """Draw samples and run teacher inference."""
        self._data_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._data_dir / f"teacher_data_{king_name}.jsonl"

        if out_path.exists():
            logger.info("Teacher data already exists: {p}", p=out_path)
            return out_path

        # Step 1: Draw samples with multiple seeds
        draw_seeds = [f"s{i}" for i in range(1, self._num_draws + 1)]
        draw_path = self._data_dir / f"drawn_{king_name}.jsonl"

        logger.info("Drawing samples with seeds: {s}", s=draw_seeds)
        cmd = [
            sys.executable, "-m", "miner.ternary.teacher_data",
            "--family", self._family,
            "--draw", *draw_seeds,
            "--write-draw",
            "--out", str(draw_path.resolve()),
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(self._ingot_repo.resolve()),
        )
        if result.returncode != 0:
            logger.error("Draw failed: {e}", e=result.stderr)
            return None

        # Step 2: Weight samples by domain weakness
        if domain_kls:
            weighted_path = self._data_dir / f"weighted_{king_name}.jsonl"
            self._apply_weights(draw_path, weighted_path, domain_kls)
            draw_path = weighted_path

        # Step 3: Run teacher inference
        logger.info("Running teacher inference")
        cmd = [
            sys.executable, "-m", "miner.ternary.teacher_data",
            "--family", self._family,
            "--data", str(draw_path.resolve()),
            "--out", str(out_path.resolve()),
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(self._ingot_repo.resolve()),
        )
        if result.returncode != 0:
            logger.error("Teacher inference failed: {e}", e=result.stderr)
            return None

        logger.info("Teacher data ready: {p}", p=out_path)
        return out_path

    def _apply_weights(self, input_path: Path, output_path: Path, domain_kls: dict) -> None:
        """
        Re-weight samples by domain weakness.
        weight[d] = eval_share[d] * (king_kl[d] / mean_kl)^0.5
        """
        if not domain_kls:
            return

        mean_kl = sum(domain_kls.values()) / len(domain_kls) if domain_kls else 1.0

        # Count samples per domain
        samples: list[dict] = []
        domain_counts: dict[str, int] = {}
        with open(input_path) as f:
            for line in f:
                row = json.loads(line)
                samples.append(row)
                d = row.get("domain", "unknown")
                domain_counts[d] = domain_counts.get(d, 0) + 1

        total = len(samples)
        if total == 0:
            return

        # Compute weights
        domain_weights = {}
        for domain, count in domain_counts.items():
            eval_share = count / total
            kl = domain_kls.get(domain, mean_kl)
            weight = eval_share * (kl / mean_kl) ** 0.5
            domain_weights[domain] = weight

        # Normalize weights
        w_sum = sum(domain_weights.values())
        if w_sum > 0:
            domain_weights = {d: w / w_sum for d, w in domain_weights.items()}

        # Write weighted samples (duplicate high-weight samples)
        with open(output_path, "w") as f:
            for row in samples:
                d = row.get("domain", "unknown")
                weight = domain_weights.get(d, 1.0 / total)
                # Store weight as metadata
                row["_weight"] = weight
                f.write(json.dumps(row) + "\n")

        logger.info(
            "Applied domain weights to {n} samples: {w}",
            n=total,
            w={d: f"{w:.3f}" for d, w in sorted(domain_weights.items(), key=lambda x: -x[1])[:5]},
        )
