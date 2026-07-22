"""Tests for the first-class ``review-required`` block kind (AKS-09C/AKS-09D).

``review-required`` promotes a long-standing *convention* — an un-typed
``kanban_block`` whose ``reason`` is prefixed ``"review-required: "`` — into a
first-class typed block ``kind``. It is a sticky workflow handoff to a human
reviewer:

* It is a member of :data:`VALID_BLOCK_KINDS` and appears in the model-visible
  ``kanban_block`` schema enum.
* ``kanban_block(kind="review-required", reason=...)`` persists the kind and
  reason byte-for-byte (no normalization to ``needs_input``/``capability``).
* It routes to ``blocked`` (NOT ``todo`` like ``dependency``) and is sticky:
  the dispatcher's ``recompute_ready`` never auto-promotes / retries / requeues
  it, and nothing auto-unblocks it.
* It participates in the unblock-loop breaker like the other truly-blocked
  kinds (same-kind re-blocks after an unblock escalate to ``triage``).
* Arbitrary unknown kinds are still rejected.

These complement ``test_kanban_block_kinds.py`` (loop breaker) and
``test_kanban_blocked_sticky.py`` (#28712 sticky blocks, which exercise the
legacy reason-prefix convention).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _running_task(conn, title="t"):
    """Create a task and drive it to ``running`` so block_task can act."""
    tid = kb.create_task(conn, title=title, assignee="worker")
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
    claimed = kb.claim_task(conn, tid, claimer="worker")
    assert claimed is not None
    return tid


def test_review_required_is_a_valid_block_kind() -> None:
    assert "review-required" in kb.VALID_BLOCK_KINDS
    # The pre-existing four kinds must be preserved unchanged.
    assert {"dependency", "needs_input", "capability", "transient"} <= kb.VALID_BLOCK_KINDS


def test_review_required_kind_persists_unchanged(kanban_home: Path) -> None:
    """kind and reason are stored byte-for-byte; no normalization occurs."""
    reason = "PR #12 needs human sign-off before merge"
    with kb.connect_closing() as conn:
        tid = _running_task(conn)
        assert kb.block_task(conn, tid, reason=reason, kind="review-required")
        t = kb.get_task(conn, tid)
        assert t is not None
        assert t.status == "blocked"
        assert t.block_kind == "review-required"
        assert t.block_recurrences == 1


def test_review_required_blocked_event_payload_is_exact(kanban_home: Path) -> None:
    """The ``blocked`` event stores kind ``review-required`` byte-for-byte and
    preserves the reason unchanged."""
    reason = "verify ACL change: exact `byte-for-byte` reason ✓"
    with kb.connect_closing() as conn:
        tid = _running_task(conn)
        kb.block_task(conn, tid, reason=reason, kind="review-required")
        events = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
        assert events, "expected a blocked event"
        payload = events[-1].payload or {}
        assert payload.get("kind") == "review-required"
        assert payload.get("reason") == reason


def test_review_required_is_sticky_not_auto_promoted(kanban_home: Path) -> None:
    """A ``review-required`` block is a sticky handoff: the dispatcher's
    ``recompute_ready`` must never auto-promote / retry / requeue it."""
    with kb.connect_closing() as conn:
        tid = _running_task(conn)
        kb.block_task(conn, tid, reason="needs review", kind="review-required")
        t0 = kb.get_task(conn, tid)
        assert t0 is not None and t0.status == "blocked"
        # Hammer the promotion path — exactly the dispatcher loop's behaviour.
        for _ in range(5):
            assert kb.recompute_ready(conn) == 0
            tk = kb.get_task(conn, tid)
            assert tk is not None and tk.status == "blocked"


def test_review_required_is_not_routed_to_todo_like_dependency(kanban_home: Path) -> None:
    """``review-required`` must land in ``blocked``, not ``todo``."""
    with kb.connect_closing() as conn:
        tid = _running_task(conn)
        kb.block_task(conn, tid, reason="r", kind="review-required")
        t = kb.get_task(conn, tid)
        assert t is not None and t.status == "blocked"


def test_review_required_participates_in_loop_breaker(kanban_home: Path) -> None:
    """Same-kind re-block after an unblock escalates to triage — same as the
    other truly-blocked kinds."""
    with kb.connect_closing() as conn:
        tid = _running_task(conn)
        kb.block_task(conn, tid, reason="x", kind="review-required")
        kb.unblock_task(conn, tid)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        assert kb.claim_task(conn, tid, claimer="worker") is not None
        kb.block_task(conn, tid, reason="x again", kind="review-required")
        t = kb.get_task(conn, tid)
        assert t is not None
        assert t.status == "triage"
        assert t.block_recurrences == 2
        assert t.block_kind == "review-required"


def test_unknown_kind_still_rejected(kanban_home: Path) -> None:
    """Arbitrary unknown kinds remain invalid."""
    with kb.connect_closing() as conn:
        tid = _running_task(conn)
        with pytest.raises(ValueError):
            kb.block_task(conn, tid, reason="x", kind="not-a-real-kind")
