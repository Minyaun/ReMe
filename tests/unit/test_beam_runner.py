"""Offline BEAM runner coverage with real YAML, fixture files and job orchestration."""

import json
import multiprocessing
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

from benchmark.beam import run as beam

pytestmark = pytest.mark.external_plugin


class InlinePool:
    """Exercise the pool dispatch path without starting child processes or providers."""

    def __init__(self, processes):
        assert processes == 2

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def imap_unordered(self, worker, inputs):
        """Complete tasks in reverse order to exercise result-order restoration."""
        return iter([worker(value) for value in reversed(inputs)])


@pytest.fixture
def beam_fixture(tmp_path, monkeypatch):
    """Replace provider/process boundaries; keep the runner and dataset parser real."""
    for case_id in ["1", "2", "03", "10"]:
        folder = tmp_path / "dataset" / "chats" / "1M" / case_id
        (folder / "probing_questions").mkdir(parents=True)
        chat = [
            {
                "batch_number": 1,
                "turns": [[{"role": "user", "content": f"Memory {case_id}", "time_anchor": "January-1-2025"}]],
            }
        ]
        questions = {"information_extraction": [{"question": f"Question {case_id}", "rubric": ["synthetic criterion"]}]}
        (folder / "chat.json").write_text(json.dumps(chat), encoding="utf-8")
        (folder / "probing_questions" / "probing_questions.json").write_text(json.dumps(questions), encoding="utf-8")
    apps = []

    def create_app(**_kwargs):
        """Return an isolated application stub for each selected case."""
        app = SimpleNamespace(
            context=SimpleNamespace(metadata={}, get_job_count=lambda _name: 0),
            start=AsyncMock(),
            close=AsyncMock(),
            run_job=AsyncMock(return_value=SimpleNamespace(success=True, answer="synthetic answer", metadata={})),
        )
        apps.append(app)
        return app

    monkeypatch.setattr(beam, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(beam, "create_reme_app", create_app)
    monkeypatch.setattr(beam, "setup_logging", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(beam, "_configure_worker", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(multiprocessing, "Pool", InlinePool)
    monkeypatch.setattr(beam, "threading", SimpleNamespace(Lock=threading.Lock, Event=threading.Event, Thread=Mock()))
    return tmp_path, apps


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "case_ids,start,count,expected",
    [
        ([1, 2], 0, 0, ["1", "2"]),
        (["2", "1"], 0, 0, ["2", "1"]),
        ([1, "03"], 0, 0, ["1", "03"]),
        ([1, 2, 10], 1, 1, ["2"]),
        ([], 0, 0, ["1", "2", "03", "10"]),
    ],
)
def test_configured_case_ids_reach_dataset_lookup_and_results(beam_fixture, workers, case_ids, start, count, expected):
    """Numeric YAML IDs work through ingestion, answering and saved results."""
    root, apps = beam_fixture
    config = {
        "dataset": {
            "beam_root": "dataset",
            "chat_size": "1M",
            "workspace_root": "workspaces",
            "case_ids": case_ids,
            "start_index": start,
            "num_items": count,
        },
        "evaluation": {"num_workers": workers},
        "reme": {"config": "benchmark"},
        "output": {"dir": "results", "log_to_file": False},
    }
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    beam.main(config_path=str(config_path))

    results = json.loads(next((root / "results").glob("results_*.json")).read_text(encoding="utf-8"))
    assert [result["case_id"] for result in results] == expected
    assert [result["questions"][0]["question"] for result in results] == [f"Question {case_id}" for case_id in expected]
    assert all(result["sessions_ingested"] == 1 for result in results)
    assert len(apps) == len(expected)
    for app in apps:
        app.start.assert_awaited_once()
        app.close.assert_awaited_once()


@pytest.mark.parametrize("workers", [1, 2])
def test_numeric_ids_reuse_existing_workspaces_in_eval_only(beam_fixture, workers):
    """Eval-only prechecks and dataset paths agree on the same case identity."""
    root, apps = beam_fixture
    workspace = root / "workspaces" / "1M_1" / ".reme"
    workspace.mkdir(parents=True)
    note = workspace / "preserved.md"
    note.write_text("existing memory", encoding="utf-8")
    config = {
        "dataset": {"beam_root": "dataset", "chat_size": "1M", "workspace_root": "workspaces", "case_ids": [1]},
        "evaluation": {"num_workers": workers},
        "reme": {"config": "benchmark"},
        "output": {"dir": "results", "log_to_file": False},
    }
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    beam.main(config_path=str(config_path), eval_only=True)

    results = json.loads(next((root / "results").glob("results_*.json")).read_text(encoding="utf-8"))
    assert results[0]["case_id"] == "1"
    assert results[0]["sessions_ingested"] == 0
    assert note.read_text(encoding="utf-8") == "existing memory"
    assert [call.args[0] for call in apps[0].run_job.await_args_list] == ["agentic_answer", "answer_judge"]
