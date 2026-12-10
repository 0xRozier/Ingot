"""
Submitter Agent — handles wallet setup and model submission.

Pipeline: activate → upload → ready
Uses the upstream miner.submit module for the R2 private submission flow.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from agents.base import BaseAgent, EventBus, Event
from db.store import Store


class SubmitterAgent(BaseAgent):
    name = "submitter"
    interval_s = 60

    def __init__(self, config: dict[str, Any], bus: EventBus, store: Store) -> None:
        super().__init__(config, bus, store)
        self.bus.subscribe("submit_ready", self._on_submit_ready)
        self._pending_submissions: list[dict] = []

        wallet_cfg = config.get("wallet", {})
        self._coldkey = wallet_cfg.get("coldkey", "default")
        self._hotkey = wallet_cfg.get("hotkey", "miner0")
        self._network = wallet_cfg.get("network", "finney")
        self._netuid = wallet_cfg.get("netuid", 97)

        target = config.get("target", {})
        self._family = target.get("family", "qwen35_9b")
        self._quant = target.get("quant", "q2")

        paths = config.get("paths", {})
        self._ingot_repo = Path(paths.get("ingot_repo", "ingot"))

    async def _on_submit_ready(self, event: Event) -> None:
        self._pending_submissions.append(event.data)
        logger.info(
            "Submission queued: exp={e}, smoke_kl={kl}",
            e=event.data.get("experiment_id"),
            kl=event.data.get("smoke_kl"),
        )

    async def run_once(self) -> None:
        if not self._pending_submissions:
            return

        job = self._pending_submissions.pop(0)
        exp_id = job.get("experiment_id")
        model_path = job.get("model_path")
        smoke_kl = job.get("smoke_kl", 0)
        king_kl = job.get("king_kl", 0)

        if not model_path:
            logger.error("No model path in submission job")
            return

        # Create submission record
        sub_id = self.store.create_submission(
            experiment_id=exp_id,
            hotkey=self._hotkey,
            model_path=model_path,
            smoke_kl=smoke_kl,
            king_kl_at_submit=king_kl,
        )

        try:
            await self._submit(sub_id, model_path)
        except Exception:
            logger.exception("Submission failed")
            self.store.update_submission(sub_id, status="error", error_msg="exception")
            self.emit("submission_result", submission_id=sub_id, status="error")

    async def _submit(self, sub_id: int, model_path: str) -> None:
        """Execute the full submission pipeline."""
        sys.path.insert(0, str(self._ingot_repo.resolve()))
        from miner.wallet import build_wallet, register
        from miner.submit import activate, fetch_credentials, upload, ready

        # Step 0: Build wallet
        logger.info("Building wallet: cold={c}, hot={h}", c=self._coldkey, h=self._hotkey)
        wallet = build_wallet(self._coldkey, self._hotkey)
        hotkey_ss58 = wallet.hotkey.ss58_address

        # Step 1: Ensure registered
        uid = await self._ensure_registered(wallet)
        if uid is None:
            self.store.update_submission(sub_id, status="error", error_msg="registration_failed")
            return

        # Step 2: Activate
        self.store.update_submission(sub_id, status="activating")
        logger.info("Activating submission")
        rid = activate(
            wallet,
            netuid=self._netuid,
            network=self._network,
            family=self._family,
            quant=self._quant,
            yes=True,
        )
        logger.info("Activation ID: {r}", r=rid)

        # Step 3: Fetch credentials and upload
        self.store.update_submission(sub_id, status="uploading")
        from miner.submit import submission_key
        signing_key = submission_key(hotkey_ss58)

        logger.info("Fetching upload credentials")
        creds = fetch_credentials(
            hotkey_ss58=hotkey_ss58,
            rid=rid,
            signing_key=signing_key,
            timeout_s=900,
        )

        logger.info("Uploading model")
        model_digest = upload(hotkey_ss58=hotkey_ss58, local_dir=model_path)
        logger.info("Model digest: {d}", d=model_digest)

        # Step 4: Ready
        self.store.update_submission(sub_id, status="ready")
        logger.info("Committing ready signal")
        ready(
            wallet,
            netuid=self._netuid,
            network=self._network,
            model_digest=model_digest,
            yes=True,
        )

        logger.info("Submission {id} complete!", id=sub_id)
        self.store.update_submission(sub_id, status="pending")  # awaiting eval result
        self.emit("submission_result", submission_id=sub_id, status="submitted")

    async def _ensure_registered(self, wallet: Any) -> int | None:
        """Ensure the hotkey is registered on SN97."""
        try:
            from miner.wallet import register
            uid = register(
                self._coldkey,
                self._hotkey,
                self._netuid,
                self._network,
                yes=True,
            )
            if uid is not None:
                logger.info("Registered with UID {u}", u=uid)
            return uid
        except Exception as e:
            if "already registered" in str(e).lower():
                logger.info("Hotkey already registered")
                return 0  # placeholder, already registered
            logger.exception("Registration failed")
            return None
