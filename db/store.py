"""SQLite persistence layer for the Ingot miner."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

_SCHEMA = Path(__file__).with_name("schema.sql").read_text()


@dataclass
class Experiment:
    id: int
    strategy: str
    config: dict
    status: str
    parent_id: int | None = None
    base_gguf: str | None = None
    output_path: str | None = None
    train_kl: float | None = None
    holdout_kl: float | None = None
    smoke_kl: float | None = None
    codes_flipped: int | None = None
    gpu_hours: float = 0
    gpu_cost: float = 0
    created_at: str = ""
    finished_at: str | None = None


@dataclass
class KingRecord:
    id: int
    king_name: str
    king_kl: float
    domain_kls: dict = field(default_factory=dict)
    observed_at: str = ""


@dataclass
class Submission:
    id: int
    experiment_id: int
    hotkey: str
    model_path: str
    smoke_kl: float
    king_kl_at_submit: float
    status: str
    error_msg: str | None = None
    created_at: str = ""
    finished_at: str | None = None


class Store:
    """Thread-safe SQLite store. Each call acquires its own connection."""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Experiments ──────────────────────────────────────────────

    def create_experiment(
        self,
        strategy: str,
        config: dict | None = None,
        parent_id: int | None = None,
        base_gguf: str | None = None,
    ) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO experiments (strategy, config_json, parent_id, base_gguf)
                   VALUES (?, ?, ?, ?)""",
                (strategy, json.dumps(config or {}), parent_id, base_gguf),
            )
            return cur.lastrowid  # type: ignore[return-value]

    def update_experiment(self, exp_id: int, **kwargs: Any) -> None:
        allowed = {
            "status", "output_path", "train_kl", "holdout_kl", "smoke_kl",
            "codes_flipped", "gpu_hours", "gpu_cost", "finished_at",
        }
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return
        cols = ", ".join(f"{k} = ?" for k in updates)
        with self._conn() as conn:
            conn.execute(
                f"UPDATE experiments SET {cols} WHERE id = ?",
                (*updates.values(), exp_id),
            )

    def get_experiment(self, exp_id: int) -> Experiment | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE id = ?", (exp_id,)
            ).fetchone()
        return self._to_experiment(row) if row else None

    def list_experiments(
        self, status: str | None = None, strategy: str | None = None, limit: int = 50
    ) -> list[Experiment]:
        clauses, params = [], []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if strategy:
            clauses.append("strategy = ?")
            params.append(strategy)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM experiments{where} ORDER BY id DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [self._to_experiment(r) for r in rows]

    @staticmethod
    def _to_experiment(row: sqlite3.Row) -> Experiment:
        return Experiment(
            id=row["id"],
            strategy=row["strategy"],
            config=json.loads(row["config_json"]),
            status=row["status"],
            parent_id=row["parent_id"],
            base_gguf=row["base_gguf"],
            output_path=row["output_path"],
            train_kl=row["train_kl"],
            holdout_kl=row["holdout_kl"],
            smoke_kl=row["smoke_kl"],
            codes_flipped=row["codes_flipped"],
            gpu_hours=row["gpu_hours"],
            gpu_cost=row["gpu_cost"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
        )

    # ── King History ─────────────────────────────────────────────

    def record_king(self, king_name: str, king_kl: float, domain_kls: dict) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO king_history (king_name, king_kl, domain_kls_json)
                   VALUES (?, ?, ?)""",
                (king_name, king_kl, json.dumps(domain_kls)),
            )
            return cur.lastrowid  # type: ignore[return-value]

    def latest_king(self) -> KingRecord | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM king_history ORDER BY observed_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return KingRecord(
            id=row["id"],
            king_name=row["king_name"],
            king_kl=row["king_kl"],
            domain_kls=json.loads(row["domain_kls_json"]),
            observed_at=row["observed_at"],
        )

    # ── Submissions ──────────────────────────────────────────────

    def create_submission(
        self,
        experiment_id: int,
        hotkey: str,
        model_path: str,
        smoke_kl: float,
        king_kl_at_submit: float,
    ) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO submissions
                   (experiment_id, hotkey, model_path, smoke_kl, king_kl_at_submit)
                   VALUES (?, ?, ?, ?, ?)""",
                (experiment_id, hotkey, model_path, smoke_kl, king_kl_at_submit),
            )
            return cur.lastrowid  # type: ignore[return-value]

    def update_submission(self, sub_id: int, **kwargs: Any) -> None:
        allowed = {"status", "error_msg", "finished_at"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return
        cols = ", ".join(f"{k} = ?" for k in updates)
        with self._conn() as conn:
            conn.execute(
                f"UPDATE submissions SET {cols} WHERE id = ?",
                (*updates.values(), sub_id),
            )

    def latest_submission(self) -> Submission | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM submissions ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return self._to_submission(row)

    def list_submissions(self, status: str | None = None, limit: int = 20) -> list[Submission]:
        if status:
            q = "SELECT * FROM submissions WHERE status = ? ORDER BY id DESC LIMIT ?"
            params: tuple = (status, limit)
        else:
            q = "SELECT * FROM submissions ORDER BY id DESC LIMIT ?"
            params = (limit,)
        with self._conn() as conn:
            rows = conn.execute(q, params).fetchall()
        return [self._to_submission(r) for r in rows]

    @staticmethod
    def _to_submission(row: sqlite3.Row) -> Submission:
        return Submission(
            id=row["id"],
            experiment_id=row["experiment_id"],
            hotkey=row["hotkey"],
            model_path=row["model_path"],
            smoke_kl=row["smoke_kl"],
            king_kl_at_submit=row["king_kl_at_submit"],
            status=row["status"],
            error_msg=row["error_msg"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
        )

    # ── Agent State ──────────────────────────────────────────────

    def save_agent_state(self, agent_name: str, state: dict) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO agent_state (agent_name, state_json, updated_at)
                   VALUES (?, ?, datetime('now'))
                   ON CONFLICT(agent_name) DO UPDATE
                   SET state_json = excluded.state_json,
                       updated_at = excluded.updated_at""",
                (agent_name, json.dumps(state)),
            )

    def load_agent_state(self, agent_name: str) -> dict:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT state_json FROM agent_state WHERE agent_name = ?",
                (agent_name,),
            ).fetchone()
        return json.loads(row["state_json"]) if row else {}
