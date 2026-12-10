"""
Scout Agent — monitors the Ingot competition state.

Polls the public API for king changes and analyzes per-domain weaknesses.
Publishes ``king_changed`` events when a new king is detected.
"""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp
from loguru import logger

from agents.base import BaseAgent, EventBus, Event
from db.store import Store


class ScoutAgent(BaseAgent):
    name = "scout"

    def __init__(self, config: dict[str, Any], bus: EventBus, store: Store) -> None:
        super().__init__(config, bus, store)
        api_cfg = config.get("api", {})
        self.state_url = api_cfg.get("state_url", "https://theingot.ai/api/state.json")
        self.interval_s = api_cfg.get("poll_interval_s", 300)
        self._last_king: str | None = None
        target = config.get("target", {})
        self._family = target.get("family", "qwen35_9b")
        self._quant = target.get("quant", "q2")

    def setup(self) -> None:
        state = self.load_state()
        self._last_king = state.get("last_king")

    async def run_once(self) -> None:
        state = await self._fetch_state()
        if state is None:
            return

        # API structure: competitions[] with family/quant/king
        competitions = state.get("competitions", [])
        pair_state = None
        for comp in competitions:
            if comp.get("family") == self._family and comp.get("quant") == self._quant:
                pair_state = comp
                break

        if not pair_state:
            logger.warning(
                "Competition {f}.{q} not found in API state",
                f=self._family, q=self._quant,
            )
            return

        king_info = pair_state.get("king", {})
        king_name = king_info.get("name", "")
        king_kl = king_info.get("score")
        # Per-domain KLs are not in the state.json — they come from weak_spots analysis
        domain_kls: dict[str, float] = {}

        if not king_name:
            logger.debug("No king yet for {p}", p=pair_key)
            return

        if king_name != self._last_king:
            logger.info(
                "New king detected: {k} (KL={kl})",
                k=king_name,
                kl=king_kl,
            )
            self._last_king = king_name
            self.save_state({"last_king": king_name})

            # Record in DB
            self.store.record_king(king_name, king_kl or 0.0, domain_kls)

            # Compute weak spots ranking
            weak_spots = self._rank_weaknesses(domain_kls)

            self.emit(
                "king_changed",
                king_name=king_name,
                king_kl=king_kl,
                domain_kls=domain_kls,
                weak_spots=weak_spots,
            )
        else:
            logger.debug("King unchanged: {k}", k=king_name)

    async def _fetch_state(self) -> dict | None:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(self.state_url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if resp.status != 200:
                        logger.warning("API returned status {s}", s=resp.status)
                        return None
                    return await resp.json()
        except Exception:
            logger.exception("Failed to fetch competition state")
            return None

    @staticmethod
    def _rank_weaknesses(domain_kls: dict[str, float]) -> list[dict]:
        """Rank domains by KL (worst first) — these are opportunities."""
        if not domain_kls:
            return []
        mean_kl = sum(domain_kls.values()) / len(domain_kls)
        ranked = []
        for domain, kl in sorted(domain_kls.items(), key=lambda x: -x[1]):
            ranked.append({
                "domain": domain,
                "kl": kl,
                "ratio_to_mean": kl / mean_kl if mean_kl > 0 else 1.0,
            })
        return ranked
