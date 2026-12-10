"""
Ingot Miner Daemon — launches all agents in a single asyncio event loop.

Usage:
    python daemon.py [--config config/miner.yaml]
"""

from __future__ import annotations

import asyncio
import signal
import sys
from pathlib import Path

from loguru import logger

from agents.base import EventBus, load_config
from agents.scout import ScoutAgent
from agents.experiment_tracker import ExperimentTracker
from agents.data_agent import DataAgent
from agents.trainer import TrainerAgent
from agents.evaluator import EvaluatorAgent
from agents.submitter import SubmitterAgent
from agents.orchestrator import OrchestratorAgent
from db.store import Store


def build_agents(config: dict, bus: EventBus, store: Store) -> list:
    """Instantiate all agents with shared config, bus, and store."""
    return [
        OrchestratorAgent(config, bus, store),
        ScoutAgent(config, bus, store),
        ExperimentTracker(config, bus, store),
        DataAgent(config, bus, store),
        TrainerAgent(config, bus, store),
        EvaluatorAgent(config, bus, store),
        SubmitterAgent(config, bus, store),
    ]


async def run(config_path: str) -> None:
    config = load_config(config_path)
    db_path = Path(config.get("paths", {}).get("db_path", "ingot_miner.db"))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = Store(db_path)
    bus = EventBus()
    agents = build_agents(config, bus, store)

    # Gather all tasks: event dispatcher + each agent loop
    tasks = [asyncio.create_task(bus.dispatch_loop(), name="event_bus")]
    for agent in agents:
        tasks.append(asyncio.create_task(agent.start(), name=agent.name))

    # Graceful shutdown on SIGINT / SIGTERM
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: _shutdown(agents, tasks))

    logger.info("Daemon started with {} agents", len(agents))
    await asyncio.gather(*tasks, return_exceptions=True)
    logger.info("Daemon shut down")


def _shutdown(agents: list, tasks: list[asyncio.Task]) -> None:
    logger.info("Shutdown requested")
    for agent in agents:
        agent.stop()
    for task in tasks:
        task.cancel()


def main() -> None:
    config_path = "config/miner.yaml"
    if "--config" in sys.argv:
        idx = sys.argv.index("--config")
        config_path = sys.argv[idx + 1]
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level:<7} | {name}:{function} | {message}")
    logger.add("logs/daemon.log", rotation="50 MB", retention=5, level="DEBUG")
    asyncio.run(run(config_path))


if __name__ == "__main__":
    main()
