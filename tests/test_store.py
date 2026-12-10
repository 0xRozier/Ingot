"""Tests for the SQLite persistence layer."""

import tempfile
from pathlib import Path

import pytest

from db.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.db")


class TestExperiments:
    def test_create_and_get(self, store):
        exp_id = store.create_experiment("scale_optim", config={"lr": 0.01})
        exp = store.get_experiment(exp_id)
        assert exp is not None
        assert exp.strategy == "scale_optim"
        assert exp.config == {"lr": 0.01}
        assert exp.status == "running"

    def test_update(self, store):
        exp_id = store.create_experiment("greedy_codes")
        store.update_experiment(exp_id, status="completed", smoke_kl=0.065, codes_flipped=1234)
        exp = store.get_experiment(exp_id)
        assert exp.status == "completed"
        assert exp.smoke_kl == 0.065
        assert exp.codes_flipped == 1234

    def test_list_by_status(self, store):
        store.create_experiment("scale_optim")
        id2 = store.create_experiment("greedy_codes")
        store.update_experiment(id2, status="completed")
        store.create_experiment("layerwise_kd")

        running = store.list_experiments(status="running")
        assert len(running) == 2

        completed = store.list_experiments(status="completed")
        assert len(completed) == 1
        assert completed[0].strategy == "greedy_codes"

    def test_list_by_strategy(self, store):
        store.create_experiment("scale_optim")
        store.create_experiment("scale_optim")
        store.create_experiment("greedy_codes")

        so = store.list_experiments(strategy="scale_optim")
        assert len(so) == 2

    def test_get_nonexistent(self, store):
        assert store.get_experiment(9999) is None

    def test_parent_id(self, store):
        id1 = store.create_experiment("scale_optim")
        id2 = store.create_experiment("greedy_codes", parent_id=id1)
        exp = store.get_experiment(id2)
        assert exp.parent_id == id1


class TestKingHistory:
    def test_record_and_latest(self, store):
        store.record_king("GENESIS", 0.102, {"math": 0.12, "code": 0.09})
        store.record_king("Ingot-I-9B-Q2", 0.097, {"math": 0.11, "code": 0.085})

        king = store.latest_king()
        assert king is not None
        assert king.king_name == "Ingot-I-9B-Q2"
        assert king.king_kl == 0.097
        assert king.domain_kls["math"] == 0.11

    def test_no_king(self, store):
        assert store.latest_king() is None


class TestSubmissions:
    def test_create_and_update(self, store):
        exp_id = store.create_experiment("composite")
        sub_id = store.create_submission(
            experiment_id=exp_id,
            hotkey="5abc123",
            model_path="/models/output.gguf",
            smoke_kl=0.052,
            king_kl_at_submit=0.0565,
        )

        sub = store.latest_submission()
        assert sub is not None
        assert sub.hotkey == "5abc123"
        assert sub.smoke_kl == 0.052
        assert sub.status == "pending"

        store.update_submission(sub_id, status="uploading")
        subs = store.list_submissions(status="uploading")
        assert len(subs) == 1

    def test_no_submissions(self, store):
        assert store.latest_submission() is None


class TestAgentState:
    def test_save_and_load(self, store):
        store.save_agent_state("scout", {"last_king": "Ingot-XXII", "phase": "wait"})
        state = store.load_agent_state("scout")
        assert state["last_king"] == "Ingot-XXII"

    def test_overwrite(self, store):
        store.save_agent_state("scout", {"v": 1})
        store.save_agent_state("scout", {"v": 2})
        assert store.load_agent_state("scout") == {"v": 2}

    def test_load_nonexistent(self, store):
        assert store.load_agent_state("unknown") == {}
