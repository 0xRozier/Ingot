"""Base agent and event bus for inter-agent communication."""

from __future__ import annotations

import asyncio
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Awaitable

import yaml
from loguru import logger

from db.store import Store


@dataclass
class Event:
    """An event published on the bus."""
    name: str
    data: dict = field(default_factory=dict)
    source: str = ""


# Type alias for async event handlers
Handler = Callable[[Event], Awaitable[None]]


class EventBus:
    """Simple async pub/sub for inter-agent coordination."""

    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = {}
        self._queue: asyncio.Queue[Event] = asyncio.Queue()

    def subscribe(self, event_name: str, handler: Handler) -> None:
        self._handlers.setdefault(event_name, []).append(handler)

    def publish(self, event: Event) -> None:
        self._queue.put_nowait(event)

    async def dispatch_loop(self) -> None:
        """Run forever, dispatching events to subscribers."""
        while True:
            event = await self._queue.get()
            handlers = self._handlers.get(event.name, [])
            for handler in handlers:
                try:
                    await handler(event)
                except Exception:
                    logger.exception(
                        "Handler {h} failed on event {e}",
                        h=handler.__qualname__,
                        e=event.name,
                    )
            self._queue.task_done()


class BaseAgent(ABC):
    """
    Base class for all agents.

    Subclasses implement ``run_once()`` which is called repeatedly
    with ``interval_s`` seconds of sleep between invocations.
    """

    name: str = "base"
    interval_s: float = 60.0

    def __init__(self, config: dict[str, Any], bus: EventBus, store: Store) -> None:
        self.config = config
        self.bus = bus
        self.store = store
        self._running = False

    # ── lifecycle ─────────────────────────────────────────────

    async def start(self) -> None:
        """Start the agent loop."""
        self._running = True
        logger.info("Agent {n} starting (interval={i}s)", n=self.name, i=self.interval_s)
        self.setup()
        while self._running:
            try:
                await self.run_once()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Agent {n} run_once failed", n=self.name)
            await asyncio.sleep(self.interval_s)
        logger.info("Agent {n} stopped", n=self.name)

    def stop(self) -> None:
        self._running = False

    def setup(self) -> None:
        """Optional hook called once before the first run_once."""

    @abstractmethod
    async def run_once(self) -> None:
        """Execute one iteration of the agent's work."""

    # ── helpers ───────────────────────────────────────────────

    def ensure_ingot_paths(self) -> None:
        """Add ingot/ and ingot/src/ to sys.path so upstream imports work."""
        ingot_root = Path(self.config.get("paths", {}).get("ingot_repo", "ingot")).resolve()
        for p in (str(ingot_root), str(ingot_root / "src")):
            if p not in sys.path:
                sys.path.insert(0, p)

    def emit(self, event_name: str, **data: Any) -> None:
        """Publish an event on the bus."""
        self.bus.publish(Event(name=event_name, data=data, source=self.name))

    def save_state(self, state: dict) -> None:
        self.store.save_agent_state(self.name, state)

    def load_state(self) -> dict:
        return self.store.load_agent_state(self.name)


def load_config(path: str = "config/miner.yaml") -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)
