from __future__ import annotations

import json

import pytest

from daemond.models import (
    DeliveryResult,
    DeliveryState,
    MessageMode,
    NameTaken,
    Provider,
    WorkerState,
)
from daemond.protocol import MAX_EVENT_BYTES
from daemond.store import Store


@pytest.mark.parametrize("dispatcher", [None, ("session-123", "claude_session_id")])
def test_taken_name_identifies_holder_without_writing_worker_or_event(tmp_path, dispatcher) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    session_id, session_kind = dispatcher or (None, None)
    first = store.create_worker(
        name="reviewer",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        dispatcher_session_id=session_id,
        dispatcher_session_kind=session_kind,
    )
    first = store.update_worker(first.id, state=WorkerState.STOPPED)
    cursor = store.event_high_watermark()

    with pytest.raises(NameTaken) as raised:
        store.create_worker(name="reviewer", provider=Provider.CLAUDE, workspace=str(tmp_path))

    error = raised.value
    assert error.code == "name_taken"
    assert error.name == first.name
    assert error.worker_id == first.id
    assert error.state == first.state
    assert error.dispatcher_session_id == first.dispatcher_session_id
    assert error.dispatcher_session_kind == first.dispatcher_session_kind
    assert error.updated_at == first.updated_at
    dispatcher_text = f"dispatcher {session_kind} {session_id}" if dispatcher else "no dispatcher"
    assert str(error) == (
        f"worker name 'reviewer' is taken by worker {first.id} "
        f"(stopped, updated {first.updated_at}, {dispatcher_text}); "
        "send to it to resume it, or spawn under another name"
    )
    assert "\n" not in str(error)
    assert store.list_workers() == [first]
    assert store.event_high_watermark() == cursor
    assert [event.kind for event in store.events(first.id)].count("worker.spawned") == 1


def test_store_reopens_with_worker_mailbox_and_provider_identity(tmp_path) -> None:
    database = tmp_path / "state" / "daemond.sqlite3"
    store = Store(database)
    worker = store.create_worker(
        name="researcher",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        config={"model": "codex-test"},
    )
    store.update_worker(
        worker.id,
        state=WorkerState.RUNNING,
        provider_session_id="thread-123",
        active_turn_id="turn-456",
        process={"pid": 987, "marker": "owned"},
    )
    message = store.accept_message(worker.id, MessageMode.AUTO, "do the work")
    store.mark_delivering(message.id)
    store.finish_message(
        message.id,
        state=DeliveryState.DELIVERED,
        result=DeliveryResult.NEW_TURN,
        provider_ack={"threadId": "thread-123", "turnId": "turn-456"},
    )
    output = store.append_event(
        worker.id,
        "assistant.output",
        {"text": "partial result"},
        message.id,
    )

    reopened = Store(database)

    persisted_worker = reopened.get_worker("researcher")
    assert persisted_worker.provider_session_id == "thread-123"
    assert persisted_worker.active_turn_id == "turn-456"
    assert persisted_worker.process == {"marker": "owned", "pid": 987}
    assert reopened.get_message(message.id).provider_ack == {
        "threadId": "thread-123",
        "turnId": "turn-456",
    }
    assert reopened.get_event(output.id).payload == {"text": "partial result"}


def test_restart_marks_only_unacknowledged_delivery_ambiguous(tmp_path) -> None:
    database = tmp_path / "daemond.sqlite3"
    store = Store(database)
    worker = store.create_worker(name="worker", provider=Provider.CLAUDE, workspace=str(tmp_path))
    accepted = store.accept_message(worker.id, MessageMode.NEXT, "not started")
    uncertain = store.accept_message(worker.id, MessageMode.AUTO, "possibly submitted")
    store.mark_delivering(uncertain.id)

    reconciled = Store(database).reconcile_delivering()

    assert [message.id for message in reconciled] == [uncertain.id]
    assert store.get_message(accepted.id).state is DeliveryState.ACCEPTED
    ambiguous = store.get_message(uncertain.id)
    assert ambiguous.state is DeliveryState.AMBIGUOUS
    assert ambiguous.result is DeliveryResult.AMBIGUOUS
    assert ambiguous.error == {
        "code": "supervisor_restart",
        "message": "provider acknowledgement is unknown",
    }
    assert store.reconcile_delivering() == []


def test_event_cursor_is_append_only_and_worker_scoped(tmp_path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    first_worker = store.create_worker(
        name="first", provider=Provider.CODEX, workspace=str(tmp_path)
    )
    second_worker = store.create_worker(
        name="second", provider=Provider.CLAUDE, workspace=str(tmp_path)
    )
    cursor = store.events(first_worker.id)[-1].id
    one = store.append_event(first_worker.id, "assistant.delta", {"text": "a"})
    store.append_event(second_worker.id, "assistant.delta", {"text": "other"})
    two = store.append_event(first_worker.id, "turn.completed", {"status": "completed"})

    page = store.events(first_worker.id, after=cursor)

    assert [event.id for event in page] == [one.id, two.id]
    assert [event.kind for event in page] == ["assistant.delta", "turn.completed"]
    assert store.events(first_worker.id, after=two.id) == []
    assert store.get_event(one.id).payload == {"text": "a"}


def test_small_event_payload_is_stored_unchanged(tmp_path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="small", provider=Provider.CODEX, workspace=str(tmp_path))
    payload = {"method": "turn/completed", "nested": {"text": "done"}}

    event = store.append_event(worker.id, "provider.raw", payload)

    assert event.payload == payload


def test_oversized_event_truncates_long_strings_and_keeps_scalars(tmp_path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="large", provider=Provider.CODEX, workspace=str(tmp_path))
    payload = {
        "active_turn_id": "turn-1",
        "status": "completed",
        "output": "x" * (MAX_EVENT_BYTES + 1),
    }

    event = store.append_event(worker.id, "turn.completed", payload)
    encoded = json.dumps(event.payload, separators=(",", ":"), sort_keys=True).encode()

    assert len(encoded) <= MAX_EVENT_BYTES
    assert event.payload["active_turn_id"] == "turn-1"
    assert event.payload["status"] == "completed"
    assert "daemond truncated" in event.payload["output"]
    assert event.payload["daemond_truncated"] == {
        "original_bytes": len(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
    }


def test_oversized_event_with_many_medium_values_keeps_only_top_level_scalars(tmp_path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="wide", provider=Provider.CODEX, workspace=str(tmp_path))
    payload = {
        "method": "turn/completed",
        "status": "completed",
        "chunks": {str(index): "x" * 8192 for index in range(129)},
    }

    event = store.append_event(worker.id, "turn.completed", payload)
    encoded = json.dumps(event.payload, separators=(",", ":"), sort_keys=True).encode()

    assert len(encoded) <= MAX_EVENT_BYTES
    assert event.payload["method"] == "turn/completed"
    assert event.payload["status"] == "completed"
    assert "chunks" not in event.payload
    assert event.payload["daemond_truncated"]["original_bytes"] > MAX_EVENT_BYTES


def test_events_by_kind_filters_without_page_limit(tmp_path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="verbose", provider=Provider.CODEX, workspace=str(tmp_path))
    boundary = store.latest_event(worker.id)
    assert boundary is not None
    for index in range(1001):
        store.append_event(worker.id, "assistant.delta", {"index": index})
    terminal = store.append_event(worker.id, "turn.completed", {})

    events = store.events_by_kind(worker.id, {"turn.completed", "turn.failed"}, after=boundary.id)

    assert [event.id for event in events] == [terminal.id]


def test_arm_store_settles_once_and_allows_new_arm(tmp_path) -> None:
    from datetime import UTC, datetime, timedelta

    store = Store(tmp_path / "state.sqlite3")
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    deadline = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    first = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), deadline)
    assert store.worker_arm(worker.id) == first
    with pytest.raises(ValueError, match="live arm"):
        store.create_arm(worker.id, ["/bin/true"], str(tmp_path), deadline)
    settled = store.settle_arm(first.id, "completed")
    assert settled is not None
    assert store.settle_arm(first.id, "deadline") is None
    assert store.cancel_arm(first.id).state == "cancelled"
    assert store.start_arm_attempt(first.id) is None
    second = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), deadline)
    assert store.worker_arm(worker.id) == second
    assert store.cancel_arm(second.id).state == "cancelled"
    with pytest.raises(ValueError, match="limit must be positive"):
        store.list_arms(limit=0)


def test_store_migrates_legacy_arms_without_path_column(tmp_path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            "CREATE TABLE arms ("
            "id TEXT PRIMARY KEY, worker_id TEXT NOT NULL, argv_json TEXT NOT NULL, "
            "cwd TEXT NOT NULL, deadline_at TEXT NOT NULL, "
            "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), "
            "state TEXT NOT NULL, outcome TEXT, outcome_json TEXT, settled_at TEXT, "
            "attempt_started_at TEXT, finished_at TEXT, exit_code INTEGER, "
            "error_json TEXT, output TEXT);"
            "INSERT INTO arms(id,worker_id,argv_json,cwd,deadline_at,state) "
            "VALUES('a-legacy','w-legacy','[\"/bin/true\"]','/tmp','2999-01-01T00:00:00Z','done');"
        )
    store = Store(db_path)
    assert store.get_arm("a-legacy").path is None


def test_store_migrates_legacy_workers_without_context_columns(tmp_path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy_ctx.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            "CREATE TABLE workers ("
            "id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, "
            "provider TEXT NOT NULL CHECK (provider IN ('claude','codex','agy')), "
            "workspace TEXT NOT NULL, state TEXT NOT NULL, config_json TEXT NOT NULL, "
            "attribution_tag TEXT, dispatcher_session_id TEXT, dispatcher_session_kind TEXT, "
            "provider_session_id TEXT, provider_identity_json TEXT NOT NULL DEFAULT '{}', "
            "active_turn_id TEXT, process_json TEXT, last_error_json TEXT, "
            "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), "
            "updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));"
            "INSERT INTO workers(id,name,provider,workspace,state,config_json) "
            "VALUES('w-old','legacy','claude','/tmp','idle','{\"reasoning_effort\":\"high\"}');"
        )
    store = Store(db_path)
    legacy = store.get_worker("legacy")
    assert legacy.context_tokens is None
    assert legacy.context_window is None
    assert legacy.to_dict()["context_tokens"] is None
    assert legacy.to_dict()["context_window"] is None
    assert legacy.to_dict()["reasoning_effort"] == "high"

    updated = store.update_worker(legacy.id, context_tokens=42_000, context_window=1_000_000)
    assert updated.context_tokens == 42_000
    assert updated.context_window == 1_000_000
    row = store.worker_status_rows()[0]
    assert row["context_tokens"] == 42_000
    assert row["context_window"] == 1_000_000
    assert row["reasoning_effort"] == "high"


def test_delete_worker_removes_row_events_and_inbox_for_retry(tmp_path) -> None:
    store = Store(tmp_path / "delete.sqlite3")
    worker = store.create_worker(
        name="ephemeral",
        provider=Provider.CLAUDE,
        workspace=str(tmp_path),
        provider_identity={"fork_source_session_id": "src-1"},
    )
    store.accept_message(worker.id, MessageMode.AUTO, "hello")
    store.delete_worker(worker.id)

    with pytest.raises(KeyError):
        store.get_worker("ephemeral")
    recreated = store.create_worker(
        name="ephemeral", provider=Provider.CLAUDE, workspace=str(tmp_path)
    )
    assert recreated.name == "ephemeral"
    assert recreated.id != worker.id
    w = store.create_worker(name="w", provider=Provider.CODEX, workspace=str(tmp_path))
    arm = store.create_arm(w.id, ["/bin/true"], str(tmp_path), "2999-01-01T00:00:00Z", path="/opt")
    assert arm.path == "/opt"
    assert store.get_arm(arm.id).path == "/opt"


def test_store_persists_system_prompt_and_summarizes_status_and_dict(tmp_path) -> None:
    db = tmp_path / "daemond.sqlite3"
    prompt = "You are a strict reviewer.\nDo not edit files."
    store = Store(db)
    worker = store.create_worker(
        name="reviewer",
        provider=Provider.CLAUDE,
        workspace=str(tmp_path),
        config={"model": "sonnet", "system_prompt": prompt},
    )

    reopened = Store(db)
    persisted = reopened.get_worker(worker.id)
    assert persisted.config["system_prompt"] == prompt

    as_dict = persisted.to_dict()
    assert "system_prompt" not in as_dict["config"]
    assert as_dict["config"]["model"] == "sonnet"
    assert as_dict["has_system_prompt"] is True
    assert as_dict["system_prompt_chars"] == len(prompt)

    row = reopened.worker_status_rows()[0]
    assert row["has_system_prompt"] is True
    assert row["system_prompt_chars"] == len(prompt)
    assert prompt not in json.dumps(row)
