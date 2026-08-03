"""Tool-boundary coverage for task-scoped completion contracts."""

from __future__ import annotations

import json
import sqlite3

import pytest

from hermes_cli import kanban_db as kb


def _task(conn: sqlite3.Connection, task_id: str) -> kb.Task:
    task = kb.get_task(conn, task_id)
    assert task is not None
    return task


def _run(conn: sqlite3.Connection, task_id: str) -> kb.Run:
    run = kb.latest_run(conn, task_id)
    assert run is not None
    return run


def _contract() -> dict:
    return {
        "contract_schema": "hermes.task-completion-contract/v1",
        "contract_id": "test.consumer.structured-completion",
        "contract_version": 1,
        "consumer_binding": {
            "root_id": "root:test",
            "task_key": "task:test:build",
            "work_request_digest": "a" * 64,
        },
        "metadata_schema": {
            "type": "object",
            "properties": {
                "pr_number": {"type": "integer", "minimum": 1},
            },
            "required": ["pr_number"],
            "additionalProperties": False,
        },
    }


@pytest.fixture
def contracted_worker(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.setattr(kb.Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    conn = kb.connect()
    try:
        task_id = kb.create_task(
            conn,
            title="Contracted worker",
            assignee="test-worker",
            completion_contract=_contract(),
        )
        assert kb.claim_task(conn, task_id, claimer="test:worker") is not None
        run_id = _task(conn, task_id).current_run_id
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    monkeypatch.setenv("HERMES_SESSION_ID", "session:test")
    return task_id, run_id


def test_invalid_tool_call_returns_same_run_correction_then_completes_once(
    contracted_worker,
) -> None:
    from tools import kanban_tools as kt

    task_id, run_id = contracted_worker
    conn = kb.connect()
    try:
        event_ids = [event.id for event in kb.list_events(conn, task_id)]
    finally:
        conn.close()

    rejected = json.loads(
        kt._handle_complete({"summary": "missing field", "metadata": {}})
    )
    assert "error" in rejected
    assert "still in-flight" in rejected["error"]
    assert "same active run" in rejected["error"]
    conn = kb.connect()
    try:
        task = _task(conn, task_id)
        run = _run(conn, task_id)
        assert task.status == "running"
        assert task.current_run_id == run_id
        assert run.id == run_id
        assert run.status == "running"
        assert run.ended_at is None
        assert [event.id for event in kb.list_events(conn, task_id)] == event_ids
    finally:
        conn.close()

    corrected = json.loads(
        kt._handle_complete({"summary": "corrected", "metadata": {"pr_number": 23}})
    )
    assert corrected == {"ok": True, "task_id": task_id, "run_id": run_id}
    replay = json.loads(
        kt._handle_complete({"summary": "replay", "metadata": {"pr_number": 23}})
    )
    assert "error" in replay
    conn = kb.connect()
    try:
        run = _run(conn, task_id)
        assert run.id == run_id
        assert run.metadata == {
            "pr_number": 23,
            "worker_session_id": "session:test",
        }
        assert (
            len([
                event
                for event in kb.list_events(conn, task_id)
                if event.kind == "completed"
            ])
            == 1
        )
    finally:
        conn.close()


def test_model_visible_completion_schema_is_exactly_task_specific(
    contracted_worker,
) -> None:
    from tools import kanban_tools as kt
    from tools.registry import registry

    entry = registry.get_entry("kanban_complete")
    assert entry is not None
    assert entry.dynamic_schema_overrides is not None
    parameters = entry.dynamic_schema_overrides()["parameters"]
    assert parameters["properties"]["metadata"] == _contract()["metadata_schema"]
    assert "metadata" in parameters["required"]


def test_uncontracted_task_keeps_static_free_form_tool_schema(
    monkeypatch, contracted_worker
) -> None:
    from tools.registry import registry

    conn = kb.connect()
    try:
        legacy_id = kb.create_task(conn, title="Legacy task")
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", legacy_id)
    entry = registry.get_entry("kanban_complete")
    assert entry is not None
    callback = entry.dynamic_schema_overrides
    assert callback is not None
    assert callback() == {}


def test_corrupt_contract_makes_dynamic_schema_and_completion_fail_closed(
    contracted_worker,
) -> None:
    from tools import kanban_tools as kt
    from tools.registry import registry

    task_id, _ = contracted_worker
    conn = kb.connect()
    try:
        conn.execute("DROP TRIGGER tasks_completion_contract_immutable")
        conn.execute(
            "UPDATE tasks SET completion_contract_digest = ? WHERE id = ?",
            ("f" * 64, task_id),
        )
        conn.commit()
    finally:
        conn.close()

    entry = registry.get_entry("kanban_complete")
    assert entry is not None
    callback = entry.dynamic_schema_overrides
    assert callback is not None
    parameters = callback()["parameters"]
    assert parameters["additionalProperties"] is False
    assert parameters["required"] == ["__invalid_completion_contract__"]

    rejected = json.loads(
        kt._handle_complete({
            "summary": "must fail closed",
            "metadata": {"pr_number": 23},
        })
    )
    assert "contract integrity" in rejected["error"]
    assert "retry" not in rejected["error"].lower()
    conn = kb.connect()
    try:
        assert _task(conn, task_id).status == "running"
        assert _run(conn, task_id).status == "running"
        assert not any(
            event.kind == "completed" for event in kb.list_events(conn, task_id)
        )
    finally:
        conn.close()
