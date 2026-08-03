"""Hermetic regression coverage for task-scoped completion contracts."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sqlite3
from typing import Any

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


def _run44_contract() -> dict:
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


def test_run44_empty_metadata_is_rejected_before_terminal_mutation(tmp_path) -> None:
    """A contracted task stays live when required metadata is absent."""
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        task_id = kb.create_task(
            conn,
            title="Produce a structured handoff",
            completion_contract=_run44_contract(),
        )
        event_ids_before = [event.id for event in kb.list_events(conn, task_id)]

        with pytest.raises(ValueError, match="completion metadata"):
            kb.complete_task(
                conn,
                task_id,
                summary="Finished without the required field",
                metadata={},
            )

        task = _task(conn, task_id)
        assert task.status == "ready"
        assert task.completed_at is None
        assert kb.latest_run(conn, task_id) is None
        assert [event.id for event in kb.list_events(conn, task_id)] == event_ids_before
    finally:
        conn.close()


def test_contract_digest_binds_exact_task_and_integer_const_is_enforced(
    tmp_path,
) -> None:
    contract = _run44_contract()
    contract["metadata_schema"]["properties"]["schema_version"] = {
        "type": "integer",
        "const": 1,
    }
    contract["metadata_schema"]["required"].insert(0, "schema_version")
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        first_id = kb.create_task(
            conn, title="First bound task", completion_contract=contract
        )
        second_id = kb.create_task(
            conn, title="Second bound task", completion_contract=contract
        )
        first = _task(conn, first_id)
        second = _task(conn, second_id)
        canonical = json.dumps(
            contract,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        expected = hashlib.sha256(
            f"hermes.task-completion-contract/v1\0{first_id}\0{canonical}".encode()
        ).hexdigest()
        assert first.completion_contract_json == canonical
        assert first.completion_contract_digest == expected
        assert first.completion_contract_digest != second.completion_contract_digest

        with pytest.raises(kb.CompletionContractValidationError, match="constant"):
            kb.complete_task(
                conn,
                first_id,
                metadata={"schema_version": 2, "pr_number": 23},
            )
        assert _task(conn, first_id).status == "ready"
        assert (
            kb.complete_task(
                conn,
                first_id,
                metadata={"schema_version": 1, "pr_number": 23},
            )
            is True
        )
    finally:
        conn.close()


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"pr_number": None},
        {"pr_number": True},
        {"pr_number": False},
        {"pr_number": "23"},
        {"pr_number": 23.0},
        {"pr_number": 0},
        {"pr_number": -1},
        {"metadata": {"pr_number": 23}},
        {"pr_number": 23, "unexpected": 1},
    ],
    ids=[
        "missing",
        "null",
        "true",
        "false",
        "string",
        "float",
        "zero",
        "negative",
        "wrong-nesting",
        "unknown-field",
    ],
)
def test_invalid_metadata_writes_no_terminal_state_event_run_or_attachment(
    tmp_path, metadata
) -> None:
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        task_id = kb.create_task(
            conn,
            title="Validate a structured handoff",
            completion_contract=_run44_contract(),
        )
        claimed = kb.claim_task(conn, task_id, claimer="test:worker")
        assert claimed is not None
        task_before = _task(conn, task_id)
        run_before = _run(conn, task_id)
        event_ids_before = [event.id for event in kb.list_events(conn, task_id)]

        with pytest.raises(kb.CompletionContractValidationError):
            kb.complete_task(
                conn,
                task_id,
                summary="invalid handoff",
                metadata=metadata,
                expected_run_id=task_before.current_run_id,
                artifacts=[str(tmp_path / "must-not-be-staged.txt")],
            )

        task_after = _task(conn, task_id)
        run_after = _run(conn, task_id)
        assert task_after.status == "running"
        assert task_after.completed_at is None
        assert task_after.current_run_id == task_before.current_run_id
        assert task_after.completion_contract_validated_digest is None
        assert run_after.id == run_before.id
        assert run_after.status == "running"
        assert run_after.ended_at is None
        assert run_after.outcome is None
        assert run_after.metadata is None
        assert [event.id for event in kb.list_events(conn, task_id)] == event_ids_before
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM task_attachments WHERE task_id = ?", (task_id,)
            ).fetchone()[0]
            == 0
        )
    finally:
        conn.close()


def test_same_run_correction_completes_exactly_once_and_replay_is_safe(
    tmp_path,
) -> None:
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        task_id = kb.create_task(
            conn,
            title="Correct a structured handoff",
            completion_contract=_run44_contract(),
        )
        assert kb.claim_task(conn, task_id, claimer="test:worker") is not None
        run_id = _task(conn, task_id).current_run_id

        with pytest.raises(kb.CompletionContractValidationError):
            kb.complete_task(conn, task_id, metadata={}, expected_run_id=run_id)

        assert (
            kb.complete_task(
                conn,
                task_id,
                summary="corrected in the same run",
                metadata={"pr_number": 23},
                expected_run_id=run_id,
                worker_session_id="session:test",
            )
            is True
        )
        completed_task = _task(conn, task_id)
        completed_run = _run(conn, task_id)
        completed_events = [
            event
            for event in kb.list_events(conn, task_id)
            if event.kind == "completed"
        ]
        assert completed_task.status == "done"
        assert completed_task.completion_contract_validated_digest == (
            completed_task.completion_contract_digest
        )
        assert completed_run.id == run_id
        assert completed_run.status == "done"
        assert completed_run.outcome == "completed"
        assert completed_run.metadata == {
            "pr_number": 23,
            "worker_session_id": "session:test",
        }
        assert len(completed_events) == 1

        event_ids = [event.id for event in kb.list_events(conn, task_id)]
        runs = [run.id for run in kb.list_runs(conn, task_id)]
        assert (
            kb.complete_task(
                conn,
                task_id,
                metadata={"pr_number": 23},
                expected_run_id=run_id,
            )
            is False
        )
        assert [event.id for event in kb.list_events(conn, task_id)] == event_ids
        assert [run.id for run in kb.list_runs(conn, task_id)] == runs
    finally:
        conn.close()


def test_restart_preserves_contract_and_valid_completion(tmp_path) -> None:
    db_path = tmp_path / "kanban.db"
    conn = kb.connect(db_path)
    task_id = kb.create_task(
        conn,
        title="Survive restart",
        completion_contract=_run44_contract(),
    )
    original = _task(conn, task_id)
    conn.close()

    restarted = kb.connect(db_path)
    try:
        restored = _task(restarted, task_id)
        assert restored.completion_contract_json == original.completion_contract_json
        assert (
            restored.completion_contract_digest == original.completion_contract_digest
        )
        assert (
            kb.get_task_completion_metadata_schema(restarted, task_id)
            == (_run44_contract()["metadata_schema"])
        )
        assert kb.complete_task(restarted, task_id, metadata={"pr_number": 23}) is True
    finally:
        restarted.close()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda contract: contract.update(contract_version=2),
        lambda contract: contract.update(extra="unsupported"),
        lambda contract: contract["metadata_schema"].update(additionalProperties=True),
        lambda contract: contract["metadata_schema"]["properties"]["pr_number"].update(
            type="number"
        ),
        lambda contract: contract["metadata_schema"]["properties"]["pr_number"].update(
            description="unsupported"
        ),
        lambda contract: contract["metadata_schema"]["properties"].update(
            worker_session_id={"type": "integer"}
        ),
        lambda contract: contract["metadata_schema"]["properties"]["pr_number"].update(
            const=0
        ),
    ],
    ids=[
        "unknown-version",
        "unknown-envelope-key",
        "open-schema",
        "unknown-property-type",
        "unknown-schema-keyword",
        "reserved-kernel-field",
        "unsatisfiable-constant",
    ],
)
def test_malformed_or_unknown_contract_fails_before_create(tmp_path, mutate) -> None:
    contract = copy.deepcopy(_run44_contract())
    mutate(contract)
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        with pytest.raises(kb.CompletionContractIntegrityError):
            kb.create_task(
                conn, title="Rejected contract", completion_contract=contract
            )
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0] == 0
    finally:
        conn.close()


@pytest.mark.parametrize("drift", ["contract", "digest"])
def test_post_restart_contract_or_digest_drift_fails_closed(tmp_path, drift) -> None:
    db_path = tmp_path / "kanban.db"
    conn = kb.connect(db_path)
    task_id = kb.create_task(
        conn,
        title="Detect persisted drift",
        completion_contract=_run44_contract(),
    )
    conn.execute("DROP TRIGGER tasks_completion_contract_immutable")
    if drift == "contract":
        raw_contract = _task(conn, task_id).completion_contract_json
        assert raw_contract is not None
        stored = json.loads(raw_contract)
        stored["consumer_binding"]["root_id"] = "root:drifted"
        conn.execute(
            "UPDATE tasks SET completion_contract_json = ? WHERE id = ?",
            (json.dumps(stored, sort_keys=True, separators=(",", ":")), task_id),
        )
    else:
        conn.execute(
            "UPDATE tasks SET completion_contract_digest = ? WHERE id = ?",
            ("f" * 64, task_id),
        )
    conn.commit()
    conn.close()
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))

    restarted = kb.connect(db_path)
    try:
        events_before = [event.id for event in kb.list_events(restarted, task_id)]
        with pytest.raises(kb.CompletionContractIntegrityError):
            kb.complete_task(restarted, task_id, metadata={"pr_number": 23})
        assert _task(restarted, task_id).status == "ready"
        assert kb.latest_run(restarted, task_id) is None
        assert [
            event.id for event in kb.list_events(restarted, task_id)
        ] == events_before
    finally:
        restarted.close()


def test_unknown_persisted_contract_version_fails_closed_after_restart(
    tmp_path,
) -> None:
    db_path = tmp_path / "kanban.db"
    conn = kb.connect(db_path)
    task_id = kb.create_task(
        conn,
        title="Reject unknown persisted version",
        completion_contract=_run44_contract(),
    )
    conn.execute("DROP TRIGGER tasks_completion_contract_immutable")
    raw_contract = _task(conn, task_id).completion_contract_json
    assert raw_contract is not None
    stored = json.loads(raw_contract)
    stored["contract_version"] = 2
    conn.execute(
        "UPDATE tasks SET completion_contract_json = ? WHERE id = ?",
        (json.dumps(stored, sort_keys=True, separators=(",", ":")), task_id),
    )
    conn.commit()
    conn.close()
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))

    restarted = kb.connect(db_path)
    try:
        with pytest.raises(
            kb.CompletionContractIntegrityError, match="unknown contract version"
        ):
            kb.complete_task(restarted, task_id, metadata={"pr_number": 23})
        assert _task(restarted, task_id).status == "ready"
        assert kb.latest_run(restarted, task_id) is None
    finally:
        restarted.close()


def test_contract_columns_are_immutable_and_marker_is_transition_scoped(
    tmp_path,
) -> None:
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        task_id = kb.create_task(
            conn,
            title="Immutable contract",
            completion_contract=_run44_contract(),
        )
        task = _task(conn, task_id)
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute(
                "UPDATE tasks SET completion_contract_digest = ? WHERE id = ?",
                ("f" * 64, task_id),
            )
        with pytest.raises(sqlite3.IntegrityError, match="transition-scoped"):
            conn.execute(
                "UPDATE tasks SET completion_contract_validated_digest = ? WHERE id = ?",
                (task.completion_contract_digest, task_id),
            )
        assert _task(conn, task_id).completion_contract_validated_digest is None
    finally:
        conn.close()


def test_legacy_runtime_terminal_update_is_refused_by_database_guard(tmp_path) -> None:
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        task_id = kb.create_task(
            conn,
            title="Guard old runtime",
            completion_contract=_run44_contract(),
        )
        events_before = [event.id for event in kb.list_events(conn, task_id)]
        with pytest.raises(sqlite3.IntegrityError, match="validated"):
            conn.execute(
                "UPDATE tasks SET status = 'done', completed_at = 1 WHERE id = ?",
                (task_id,),
            )
        assert _task(conn, task_id).status == "ready"
        assert kb.latest_run(conn, task_id) is None
        assert [event.id for event in kb.list_events(conn, task_id)] == events_before
    finally:
        conn.close()


def test_contracted_idempotent_create_requires_matching_title_placement_and_contract(
    tmp_path,
) -> None:
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        parent = kb.create_task(conn, title="Parent")
        task_id = kb.create_task(
            conn,
            title="Idempotent child",
            assignee="worker",
            parents=(parent,),
            idempotency_key="contracted:child",
            completion_contract=_run44_contract(),
        )
        assert (
            kb.create_task(
                conn,
                title="Idempotent child",
                assignee="worker",
                parents=(parent,),
                idempotency_key="contracted:child",
                completion_contract=copy.deepcopy(_run44_contract()),
            )
            == task_id
        )

        for changed in ("title", "assignee", "parents", "contract"):
            kwargs: dict[str, Any] = {
                "title": "Idempotent child",
                "assignee": "worker",
                "parents": (parent,),
                "idempotency_key": "contracted:child",
                "completion_contract": copy.deepcopy(_run44_contract()),
            }
            if changed == "title":
                kwargs["title"] = "Different title"
            elif changed == "assignee":
                kwargs["assignee"] = "other"
            elif changed == "parents":
                kwargs["parents"] = ()
            else:
                kwargs["completion_contract"]["contract_id"] = "test.other"
            with pytest.raises(kb.CompletionContractIntegrityError):
                kb.create_task(conn, **kwargs)
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE idempotency_key = 'contracted:child'"
            ).fetchone()[0]
            == 1
        )
    finally:
        conn.close()


def test_legacy_task_keeps_free_form_completion_behavior(tmp_path) -> None:
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        task_id = kb.create_task(conn, title="Legacy task")
        assert (
            kb.complete_task(conn, task_id, metadata={"free_form": {"anything": True}})
            is True
        )
        task = _task(conn, task_id)
        assert task.status == "done"
        assert task.completion_contract_json is None
        assert task.completion_contract_digest is None
        assert task.completion_contract_validated_digest is None
        assert _run(conn, task_id).metadata == {"free_form": {"anything": True}}
    finally:
        conn.close()


def test_contracted_task_never_infers_metadata_from_completion_prose(
    monkeypatch, tmp_path
) -> None:
    workspaces = tmp_path / "workspaces"
    workspace = workspaces / "task-workspace"
    workspace.mkdir(parents=True)
    deliverable = workspace / "report.txt"
    deliverable.write_text("not an authority source", encoding="utf-8")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(workspaces))
    conn = kb.connect(tmp_path / "kanban.db")
    try:
        task_id = kb.create_task(
            conn,
            title="Do not infer metadata",
            workspace_kind="scratch",
            workspace_path=str(workspace),
            completion_contract=_run44_contract(),
        )
        assert (
            kb.complete_task(
                conn,
                task_id,
                summary=f"deliverable path mentioned only in prose: {deliverable}",
                metadata={"pr_number": 23},
            )
            is True
        )
        assert _run(conn, task_id).metadata == {"pr_number": 23}
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM task_attachments WHERE task_id = ?", (task_id,)
            ).fetchone()[0]
            == 0
        )
    finally:
        conn.close()


def test_cli_creation_transport_persists_and_reports_exact_contract(
    monkeypatch, tmp_path, capsys
) -> None:
    from hermes_cli import kanban as kanban_cli

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(kb.Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    parser = argparse.ArgumentParser()
    kanban_cli.build_parser(parser.add_subparsers())
    args = parser.parse_args([
        "kanban",
        "create",
        "CLI contracted task",
        "--completion-contract-json",
        json.dumps(_run44_contract()),
        "--json",
    ])

    assert kanban_cli.kanban_command(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["completion_contract"] == _run44_contract()
    assert output["completion_contract_digest"]
    with kb.connect_closing() as conn:
        task = _task(conn, output["id"])
        assert task.completion_contract_json is not None
        assert json.loads(task.completion_contract_json) == _run44_contract()
        assert task.completion_contract_digest == output["completion_contract_digest"]


@pytest.mark.parametrize("raw", ["not-json", "[]", "null"])
def test_cli_creation_transport_rejects_non_object_without_writes(
    monkeypatch, tmp_path, capsys, raw
) -> None:
    from hermes_cli import kanban as kanban_cli

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(kb.Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    parser = argparse.ArgumentParser()
    kanban_cli.build_parser(parser.add_subparsers())
    args = parser.parse_args([
        "kanban",
        "create",
        "Rejected CLI contract",
        "--completion-contract-json",
        raw,
    ])

    assert kanban_cli.kanban_command(args) == 2
    assert "--completion-contract-json" in capsys.readouterr().err
    with kb.connect_closing() as conn:
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_completion_cli_uses_guarded_kernel_and_current_run_identity(
    monkeypatch, tmp_path, capsys
) -> None:
    from hermes_cli import kanban as kanban_cli

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(kb.Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    with kb.connect_closing() as conn:
        task_id = kb.create_task(
            conn,
            title="CLI completion",
            completion_contract=_run44_contract(),
        )
        assert kb.claim_task(conn, task_id, claimer="test:cli") is not None
        run_id = _task(conn, task_id).current_run_id
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    monkeypatch.setenv("HERMES_SESSION_ID", "session:cli")
    parser = argparse.ArgumentParser()
    kanban_cli.build_parser(parser.add_subparsers())
    args = parser.parse_args([
        "kanban",
        "complete",
        task_id,
        "--summary",
        "valid CLI completion",
        "--metadata",
        json.dumps({"pr_number": 23}),
    ])

    assert kanban_cli.kanban_command(args) == 0
    assert f"Completed {task_id}" in capsys.readouterr().out
    with kb.connect_closing() as conn:
        run = _run(conn, task_id)
        assert run.id == run_id
        assert run.metadata == {
            "pr_number": 23,
            "worker_session_id": "session:cli",
        }
