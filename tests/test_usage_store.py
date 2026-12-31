from __future__ import annotations

import sqlite3

import pytest

from daemond.models import Provider, UsageBasis, UsageScope
from daemond.store import Store
from daemond.usage import UsageObservation


def incremental(key: str, **counters: int) -> UsageObservation:
    return UsageObservation(
        scope=UsageScope.TURN,
        basis=UsageBasis.INCREMENTAL,
        report_key=key,
        counters=counters,
        source={"provider_event": "transcript/assistant"},
    )


def cumulative(key: str, **counters: int) -> UsageObservation:
    return UsageObservation(
        scope=UsageScope.SESSION,
        basis=UsageBasis.CUMULATIVE,
        report_key=key,
        counters=counters,
        source={"provider_event": "thread/tokenUsage/updated"},
    )


def test_attribution_tag_survives_reopen_and_cannot_be_reassigned(tmp_path) -> None:
    database = tmp_path / "daemond.sqlite3"
    store = Store(database)
    worker = store.create_worker(
        name="researcher",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        attribution_tag="team-alpha",
    )
    untagged = store.create_worker(
        name="anonymous", provider=Provider.CLAUDE, workspace=str(tmp_path)
    )

    reopened = Store(database)

    assert reopened.get_worker("researcher").attribution_tag == "team-alpha"
    assert reopened.get_worker("anonymous").attribution_tag is None
    assert "attribution_tag" in reopened.events(worker.id)[0].payload
    with pytest.raises(ValueError, match="attribution_tag"):
        reopened.update_worker(untagged.id, attribution_tag="team-beta")


def test_database_without_the_tag_column_opens_with_an_unknown_tag(tmp_path) -> None:
    database = tmp_path / "daemond.sqlite3"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE workers (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            provider TEXT NOT NULL CHECK (provider IN ('claude','codex')),
            workspace TEXT NOT NULL,
            state TEXT NOT NULL,
            config_json TEXT NOT NULL,
            provider_session_id TEXT,
            active_turn_id TEXT,
            process_json TEXT,
            last_error_json TEXT,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        );
        INSERT INTO workers(id,name,provider,workspace,state,config_json)
            VALUES('old-1','legacy','codex','/tmp','idle','{}');
        """
    )
    connection.commit()
    connection.close()

    store = Store(database)

    legacy = store.get_worker("legacy")
    assert legacy.attribution_tag is None
    # The same migration adds the dispatcher columns. A worker that predates
    # them has no recorded dispatcher, while one created afterwards does.
    assert legacy.dispatcher_session_id is None
    assert legacy.dispatcher_session_kind is None

    fresh = store.create_worker(
        name="delegated",
        provider=Provider.CLAUDE,
        workspace=str(tmp_path),
        dispatcher_session_id="dispatch-1",
        dispatcher_session_kind="claude_session_id",
    )

    assert Store(database).get_worker(fresh.id).dispatcher_session_id == "dispatch-1"


def test_a_dispatcher_cannot_be_reassigned_after_the_worker_exists(tmp_path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(
        name="delegated",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        dispatcher_session_id="dispatch-1",
        dispatcher_session_kind="codex_thread_id",
    )

    with pytest.raises(ValueError, match="dispatcher_session_id"):
        store.update_worker(worker.id, dispatcher_session_id="dispatch-2")


def test_incremental_reports_add_up_once_each(tmp_path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="w", provider=Provider.CLAUDE, workspace=str(tmp_path))

    store.record_usage(worker.id, Provider.CLAUDE, incremental("msg_01", input_tokens=10))
    store.record_usage(worker.id, Provider.CLAUDE, incremental("msg_02", input_tokens=5))
    replayed = store.record_usage(
        worker.id, Provider.CLAUDE, incremental("msg_01", input_tokens=10)
    )

    assert replayed is None
    assert store.usage_totals(worker.id)["counters"] == {"input_tokens": 15}
    assert store.usage_totals(worker.id)["reports"] == {"incremental": 2, "cumulative": 0}


def test_cumulative_reports_count_only_their_latest_value_per_key(tmp_path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="w", provider=Provider.CODEX, workspace=str(tmp_path))

    store.record_usage(worker.id, Provider.CODEX, cumulative("thread:a", total_tokens=100))
    store.record_usage(worker.id, Provider.CODEX, cumulative("thread:a", total_tokens=250))
    store.record_usage(worker.id, Provider.CODEX, cumulative("thread:a", total_tokens=250))
    store.record_usage(worker.id, Provider.CODEX, cumulative("thread:b", total_tokens=7))

    totals = store.usage_totals(worker.id)

    assert totals["counters"] == {"total_tokens": 257}
    assert totals["reports"] == {"incremental": 0, "cumulative": 2}


def test_turns_without_any_report_are_counted_rather_than_guessed(tmp_path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="w", provider=Provider.CODEX, workspace=str(tmp_path))

    reported = store.append_event(worker.id, "provider.raw", {})
    store.record_usage(
        worker.id, Provider.CODEX, cumulative("thread:a", total_tokens=9), event_id=reported.id
    )
    store.append_event(worker.id, "turn.completed", {})
    store.append_event(worker.id, "turn.completed", {})

    totals = store.usage_totals(worker.id)

    assert totals["turns"] == {"observed": 2, "without_usage": 1}
    assert totals["counters"] == {"total_tokens": 9}
