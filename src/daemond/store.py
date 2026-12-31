from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Collection, Generator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from .models import (
    TURN_TERMINAL_KINDS,
    Arm,
    Budget,
    DeliveryResult,
    DeliveryState,
    Event,
    InboxMessage,
    JsonObject,
    MessageMode,
    NameTaken,
    Provider,
    SelectorKind,
    UsageBasis,
    UsageReport,
    UsageScope,
    Worker,
    WorkerState,
)
from .protocol import constrain_event_payload
from .usage import UsageObservation

_RETENTION_WORKER_PREDICATE = (
    "workers.updated_at<? "
    "AND workers.state<>'running' AND workers.active_turn_id IS NULL "
    "AND workers.process_json IS NULL "
    "AND NOT EXISTS (SELECT 1 FROM inbox WHERE inbox.worker_id=workers.id "
    "AND inbox.state IN ('accepted','queued','delivering')) "
    "AND workers.id NOT IN (SELECT worker_id FROM arms "
    "WHERE arms.state IN ('armed','due','running'))"
)
_SETTLED_ARM_STATES = ("done", "cancelled", "failed")


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _load(value: str | None) -> Any:
    return None if value is None else json.loads(value)


def _add_counters(totals: dict[str, int], counters: JsonObject) -> None:
    for name, value in counters.items():
        totals[name] = totals.get(name, 0) + int(value)


class Store:
    """Short SQLite transactions; each operation owns its connection."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def event_high_watermark(self) -> int:
        with closing(self._connect()) as connection:
            return int(connection.execute("SELECT coalesce(max(id),0) FROM events").fetchone()[0])

    def arm_high_watermark(self) -> int:
        with closing(self._connect()) as connection:
            return int(connection.execute("SELECT coalesce(max(rowid),0) FROM arms").fetchone()[0])

    def prune_event_payloads(
        self, cutoff: str, *, after: int, through: int, limit: int = 1000, apply: bool = False
    ) -> JsonObject:
        """Bound each transaction by event IDs, retaining rows and all foreign keys."""
        if limit < 1:
            raise ValueError("prune batch limit must be positive")
        marker = '{"pruned":true,"reason":"diagnostic_retention"}'
        with self.transaction(immediate=apply) as connection:
            ids = connection.execute(
                "SELECT id FROM events WHERE id>? AND id<=? ORDER BY id LIMIT ?",
                (after, through, limit),
            ).fetchall()
            if not ids:
                return {"cursor": through, "events": 0, "payload_bytes": 0}
            cursor = int(ids[-1][0])
            rows = connection.execute(
                "SELECT events.id,length(CAST(payload_json AS BLOB)) AS bytes "  # noqa: S608
                "FROM events JOIN workers ON workers.id=events.worker_id "
                "WHERE events.id>? AND events.id<=? "
                "AND events.kind IN ('provider.raw','assistant.delta') "
                f"AND events.created_at<? AND {_RETENTION_WORKER_PREDICATE} "
                "AND length(CAST(payload_json AS BLOB))>?",
                (after, cursor, cutoff, cutoff, len(marker)),
            ).fetchall()
            if apply:
                connection.executemany(
                    "UPDATE events SET payload_json=? WHERE id=?",
                    [(marker, row["id"]) for row in rows],
                )
            return {
                "cursor": cursor,
                "events": len(rows),
                "payload_bytes": sum(row["bytes"] - len(marker) for row in rows),
            }

    def prune_settled_arms(
        self, cutoff: str, *, after: int, through: int, limit: int = 1000, apply: bool = False
    ) -> JsonObject:
        """Delete expired settled arms in bounded transactions, preserving active arms."""
        if limit < 1:
            raise ValueError("prune batch limit must be positive")
        with self.transaction(immediate=apply) as connection:
            rows = connection.execute(
                "SELECT rowid,id,state,coalesce(finished_at,settled_at,created_at) AS settled_at "
                "FROM arms WHERE rowid>? AND rowid<=? ORDER BY rowid LIMIT ?",
                (after, through, limit),
            ).fetchall()
            if not rows:
                return {"cursor": through, "arms": 0}
            cursor = int(rows[-1]["rowid"])
            expired_ids = [
                (row["id"],)
                for row in rows
                if row["state"] in _SETTLED_ARM_STATES and row["settled_at"] < cutoff
            ]
            if apply and expired_ids:
                connection.executemany("DELETE FROM arms WHERE id=?", expired_ids)
            return {"cursor": cursor, "arms": len(expired_ids)}

    def vacuum(self) -> None:
        """Caller must hold the daemon lock; this is deliberately not automatic."""
        with closing(self._connect()) as connection:
            connection.execute("VACUUM")
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    @contextmanager
    def transaction(self, *, immediate: bool = False) -> Generator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS workers (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    provider TEXT NOT NULL CHECK (provider IN ('claude','codex','agy')),
                    workspace TEXT NOT NULL,
                    state TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    attribution_tag TEXT,
                    dispatcher_session_id TEXT,
                    dispatcher_session_kind TEXT,
                    provider_session_id TEXT,
                    provider_identity_json TEXT NOT NULL DEFAULT '{}',
                    active_turn_id TEXT,
                    process_json TEXT,
                    last_error_json TEXT,
                    context_tokens INTEGER,
                    context_window INTEGER,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE TABLE IF NOT EXISTS inbox (
                    id TEXT PRIMARY KEY,
                    worker_id TEXT NOT NULL REFERENCES workers(id),
                    mode TEXT NOT NULL,
                    body TEXT NOT NULL,
                    state TEXT NOT NULL,
                    result TEXT,
                    provider_ack_json TEXT,
                    error_json TEXT,
                    accepted_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    delivering_at TEXT,
                    delivered_at TEXT
                );
                CREATE INDEX IF NOT EXISTS inbox_worker_state ON inbox(worker_id,state,accepted_at);
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    worker_id TEXT NOT NULL REFERENCES workers(id),
                    message_id TEXT REFERENCES inbox(id),
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE INDEX IF NOT EXISTS events_worker_cursor ON events(worker_id,id);
                CREATE TABLE IF NOT EXISTS arms (
                    id TEXT PRIMARY KEY,
                    worker_id TEXT NOT NULL REFERENCES workers(id),
                    argv_json TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    path TEXT,
                    deadline_at TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    state TEXT NOT NULL,
                    outcome TEXT,
                    outcome_json TEXT,
                    settled_at TEXT,
                    attempt_started_at TEXT,
                    finished_at TEXT,
                    exit_code INTEGER,
                    error_json TEXT,
                    output TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS arms_one_live_worker
                    ON arms(worker_id) WHERE state='armed';
                CREATE INDEX IF NOT EXISTS arms_state ON arms(state);
                CREATE TABLE IF NOT EXISTS usage_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    worker_id TEXT NOT NULL REFERENCES workers(id),
                    message_id TEXT REFERENCES inbox(id),
                    event_id INTEGER REFERENCES events(id),
                    provider TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    basis TEXT NOT NULL,
                    report_key TEXT NOT NULL,
                    counters_json TEXT NOT NULL,
                    source_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                        DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE INDEX IF NOT EXISTS usage_reports_worker ON usage_reports(worker_id,id);
                -- An incremental report is one unit of consumption, so the same
                -- key may only be counted once. A cumulative report restates a
                -- running counter, so its progression is kept while an exact
                -- repeat (a replayed observation) is dropped.
                CREATE UNIQUE INDEX IF NOT EXISTS usage_reports_incremental
                    ON usage_reports(worker_id,report_key) WHERE basis='incremental';
                CREATE UNIQUE INDEX IF NOT EXISTS usage_reports_cumulative
                    ON usage_reports(worker_id,report_key,counters_json) WHERE basis='cumulative';
                CREATE TABLE IF NOT EXISTS budgets (
                    id TEXT PRIMARY KEY,
                    selector_kind TEXT NOT NULL CHECK (selector_kind IN ('tag','prefix')),
                    selector_value TEXT NOT NULL,
                    provider TEXT NOT NULL DEFAULT ''
                        CHECK (provider IN ('','claude','codex','agy')),
                    max_usd REAL NOT NULL CHECK (max_usd >= 0),
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    UNIQUE(selector_kind, selector_value, provider)
                );
                """
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(workers)")}
            if "provider_identity_json" not in columns:
                connection.execute(
                    "ALTER TABLE workers ADD COLUMN provider_identity_json "
                    "TEXT NOT NULL DEFAULT '{}'"
                )
            if "attribution_tag" not in columns:
                # Workers created before tags existed keep an unknown tag rather
                # than being assigned a guessed one.
                connection.execute("ALTER TABLE workers ADD COLUMN attribution_tag TEXT")
            if "dispatcher_session_id" not in columns:
                # Workers spawned before dispatcher capture existed have no
                # recorded dispatcher and stay unattributed rather than being
                # attached to a guessed parent session.
                connection.execute("ALTER TABLE workers ADD COLUMN dispatcher_session_id TEXT")
                connection.execute("ALTER TABLE workers ADD COLUMN dispatcher_session_kind TEXT")
            if "context_tokens" not in columns:
                connection.execute("ALTER TABLE workers ADD COLUMN context_tokens INTEGER")
            if "context_window" not in columns:
                connection.execute("ALTER TABLE workers ADD COLUMN context_window INTEGER")
            arm_columns = {row[1] for row in connection.execute("PRAGMA table_info(arms)")}
            if "path" not in arm_columns:
                connection.execute("ALTER TABLE arms ADD COLUMN path TEXT")
            self._widen_provider_check(connection)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS workers_attribution_tag ON workers(attribution_tag)"
            )

    @staticmethod
    def _widen_provider_check(connection: sqlite3.Connection) -> None:
        """Let a database created before agy existed store agy workers.

        SQLite cannot alter a CHECK constraint, so the workers table is rebuilt
        under the new one. Foreign keys are suspended for the swap: the other
        tables name ``workers`` and point at the rebuilt table once it is
        renamed into place.
        """

        (schema,) = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='workers'"
        ).fetchone()
        old_check = "CHECK (provider IN ('claude','codex'))"
        if old_check not in schema:
            return
        columns = ", ".join(row[1] for row in connection.execute("PRAGMA table_info(workers)"))
        rebuilt = schema.replace(old_check, "CHECK (provider IN ('claude','codex','agy'))").replace(
            "CREATE TABLE workers", "CREATE TABLE workers_widened", 1
        )
        connection.commit()
        connection.execute("PRAGMA foreign_keys=OFF")
        try:
            connection.execute("BEGIN IMMEDIATE")
            (current,) = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='workers'"
            ).fetchone()
            if old_check not in current:
                # Another process widened it while this one waited for the lock.
                connection.execute("COMMIT")
                return
            connection.execute(rebuilt)
            connection.execute(
                f"INSERT INTO workers_widened ({columns}) SELECT {columns} FROM workers"  # noqa: S608
            )
            connection.execute("DROP TABLE workers")
            connection.execute("ALTER TABLE workers_widened RENAME TO workers")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise sqlite3.IntegrityError("workers rebuild broke a foreign key")
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.execute("PRAGMA foreign_keys=ON")

    def create_worker(
        self,
        *,
        name: str,
        provider: Provider,
        workspace: str,
        config: JsonObject | None = None,
        worker_id: str | None = None,
        attribution_tag: str | None = None,
        dispatcher_session_id: str | None = None,
        dispatcher_session_kind: str | None = None,
        provider_identity: JsonObject | None = None,
        context_tokens: int | None = None,
        context_window: int | None = None,
        forked_from: JsonObject | None = None,
    ) -> Worker:
        worker_id = worker_id or str(uuid.uuid4())
        with self.transaction(immediate=True) as connection:
            holder = connection.execute(
                "SELECT id,state,dispatcher_session_id,dispatcher_session_kind,updated_at "
                "FROM workers WHERE name=?",
                (name,),
            ).fetchone()
            if holder is not None:
                raise NameTaken(
                    name=name,
                    worker_id=holder["id"],
                    state=WorkerState(holder["state"]),
                    dispatcher_session_id=holder["dispatcher_session_id"],
                    dispatcher_session_kind=holder["dispatcher_session_kind"],
                    updated_at=holder["updated_at"],
                )
            connection.execute(
                "INSERT INTO workers(id,name,provider,workspace,state,config_json,attribution_tag,"
                "dispatcher_session_id,dispatcher_session_kind,provider_identity_json,"
                "context_tokens,context_window) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    worker_id,
                    name,
                    provider,
                    workspace,
                    WorkerState.IDLE,
                    _json(config or {}),
                    attribution_tag,
                    dispatcher_session_id,
                    dispatcher_session_kind,
                    _json(provider_identity or {}),
                    context_tokens,
                    context_window,
                ),
            )
            spawn_payload: JsonObject = {
                "name": name,
                "provider": provider,
                "attribution_tag": attribution_tag,
                "dispatcher_session_id": dispatcher_session_id,
                "dispatcher_session_kind": dispatcher_session_kind,
            }
            if forked_from is not None:
                spawn_payload["forked_from"] = forked_from
            connection.execute(
                "INSERT INTO events(worker_id,kind,payload_json) VALUES(?,?,?)",
                (
                    worker_id,
                    "worker.spawned",
                    _json(spawn_payload),
                ),
            )
        return self.get_worker(worker_id)

    def delete_worker(self, worker_id: str) -> None:
        with self.transaction(immediate=True) as connection:
            connection.execute("DELETE FROM usage_reports WHERE worker_id=?", (worker_id,))
            connection.execute("DELETE FROM arms WHERE worker_id=?", (worker_id,))
            connection.execute("DELETE FROM events WHERE worker_id=?", (worker_id,))
            connection.execute("DELETE FROM inbox WHERE worker_id=?", (worker_id,))
            connection.execute("DELETE FROM workers WHERE id=?", (worker_id,))

    def get_worker(self, reference: str) -> Worker:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM workers WHERE id=? OR name=? ORDER BY id=? DESC LIMIT 1",
                (reference, reference, reference),
            ).fetchone()
        if row is None:
            raise KeyError(f"worker not found: {reference}")
        return self._worker(row)

    def list_workers(self) -> list[Worker]:
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT * FROM workers ORDER BY created_at,id").fetchall()
        return [self._worker(row) for row in rows]

    def create_arm(
        self,
        worker_id: str,
        argv: list[str],
        cwd: str,
        deadline_at: str,
        path: str | None = None,
    ) -> Arm:
        arm_id = str(uuid.uuid4())
        try:
            with self.transaction(immediate=True) as connection:
                connection.execute(
                    "INSERT INTO arms(id,worker_id,argv_json,cwd,path,deadline_at,state) "
                    "VALUES(?,?,?,?,?,?,'armed')",
                    (arm_id, worker_id, _json(argv), cwd, path, deadline_at),
                )
        except sqlite3.IntegrityError as error:
            raise ValueError(f"worker already has a live arm: {worker_id}") from error
        return self.get_arm(arm_id)

    def get_arm(self, arm_id: str) -> Arm:
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT * FROM arms WHERE id=?", (arm_id,)).fetchone()
        if row is None:
            raise KeyError(f"arm not found: {arm_id}")
        return self._arm(row)

    def worker_arm(self, worker_id: str) -> Arm | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM arms WHERE worker_id=? ORDER BY created_at DESC,rowid DESC LIMIT 1",
                (worker_id,),
            ).fetchone()
        return self._arm(row) if row is not None else None

    def armed_worker_ids(self) -> list[str]:
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT worker_id FROM arms WHERE state='armed'").fetchall()
        return [str(row["worker_id"]) for row in rows]

    def pending_delivery_count(self, worker_id: str) -> int:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT count(*) FROM inbox WHERE worker_id=? "
                "AND state IN ('accepted','queued','delivering')",
                (worker_id,),
            ).fetchone()
        return int(row[0])

    def list_arms(
        self, *, states: tuple[str, ...] | None = None, limit: int | None = 100
    ) -> list[Arm]:
        if limit is not None and limit < 1:
            raise ValueError("arm list limit must be positive")
        query = "SELECT * FROM arms"
        params: tuple[Any, ...] = ()
        if states:
            query += " WHERE state IN (" + ",".join("?" for _ in states) + ")"
            params = states
        query += " ORDER BY created_at DESC,rowid DESC"
        if limit is not None:
            query += " LIMIT ?"
            params = (*params, limit)
        with closing(self._connect()) as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._arm(row) for row in rows]

    def settle_arm(self, arm_id: str, outcome: str) -> Arm | None:
        with self.transaction(immediate=True) as connection:
            row = connection.execute(
                "SELECT arms.worker_id,workers.name,workers.attribution_tag,"
                "workers.last_error_json "
                "FROM arms JOIN workers ON workers.id=arms.worker_id "
                "WHERE arms.id=? AND arms.state='armed'",
                (arm_id,),
            ).fetchone()
            if row is None:
                return None
            queued = connection.execute(
                "SELECT count(*) FROM inbox WHERE worker_id=? AND state IN ('accepted','queued')",
                (row["worker_id"],),
            ).fetchone()[0]
            event = connection.execute(
                "SELECT id FROM events WHERE worker_id=? ORDER BY id DESC LIMIT 1",
                (row["worker_id"],),
            ).fetchone()
            last_error = _load(row["last_error_json"]) or {}
            details = {
                "worker": row["name"],
                "tag": row["attribution_tag"],
                "queued": queued,
                "event_id": event["id"] if event else 0,
                "error": last_error.get("message"),
            }
            changed = connection.execute(
                "UPDATE arms SET state='due',outcome=?,outcome_json=?,"
                "settled_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                "WHERE id=? AND state='armed'",
                (outcome, _json(details), arm_id),
            ).rowcount
        return self.get_arm(arm_id) if changed else None

    def cancel_arm(self, arm_id: str) -> Arm:
        with self.transaction(immediate=True) as connection:
            connection.execute(
                "UPDATE arms SET state='cancelled',settled_at="
                "strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                "WHERE id=? AND state IN ('armed','due')",
                (arm_id,),
            )
        return self.get_arm(arm_id)

    def start_arm_attempt(self, arm_id: str) -> Arm | None:
        with self.transaction(immediate=True) as connection:
            changed = connection.execute(
                "UPDATE arms SET state='running',attempt_started_at="
                "strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=? AND state IN ('due','running')",
                (arm_id,),
            ).rowcount
        return self.get_arm(arm_id) if changed else None

    def finish_arm(
        self, arm_id: str, exit_code: int | None, error: JsonObject | None, output: str
    ) -> Arm:
        with self.transaction(immediate=True) as connection:
            connection.execute(
                "UPDATE arms SET state='done',finished_at=strftime('%Y-%m-%dT%H:%M:%fZ','now'),"
                "exit_code=?,error_json=?,output=? WHERE id=? AND state='running'",
                (exit_code, _json(error) if error is not None else None, output, arm_id),
            )
        return self.get_arm(arm_id)

    def worker_status_rows(
        self,
        *,
        state: WorkerState | None = None,
        active_only: bool = False,
        limit: int | None = None,
        tag: str | None = None,
        prefix: str | None = None,
    ) -> list[JsonObject]:
        with closing(self._connect()) as connection:
            return self._worker_status_rows(
                connection,
                state=state,
                active_only=active_only,
                limit=limit,
                tag=tag,
                prefix=prefix,
            )

    def worker_status_listing(
        self,
        *,
        state: WorkerState | None = None,
        active_only: bool = False,
        limit: int | None = None,
        tag: str | None = None,
        prefix: str | None = None,
    ) -> tuple[list[JsonObject], dict[str, int]]:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN")
            rows = self._worker_status_rows(
                connection,
                state=state,
                active_only=active_only,
                limit=limit,
                tag=tag,
                prefix=prefix,
            )
            term_clauses = ["state IN ('interrupted','failed','stopped')"]
            term_params: list[Any] = []
            if tag is not None:
                term_clauses.append("attribution_tag=?")
                term_params.append(tag)
            if prefix is not None:
                clause, p_params = self.prefix_clause(prefix)
                term_clauses.append(clause)
                term_params.extend(p_params)
            counts = connection.execute(
                f"SELECT state, COUNT(*) AS count FROM workers "  # noqa: S608
                f"WHERE {' AND '.join(term_clauses)} GROUP BY state",
                term_params,
            ).fetchall()
        return rows, {row["state"]: row["count"] for row in counts}

    def _worker_status_rows(
        self,
        connection: sqlite3.Connection,
        *,
        state: WorkerState | None,
        active_only: bool,
        limit: int | None,
        tag: str | None = None,
        prefix: str | None = None,
    ) -> list[JsonObject]:
        clauses: list[str] = []
        params: list[Any] = []
        if state is not None:
            clauses.append("state=?")
            params.append(state)
        elif active_only:
            clauses.append("state IN ('idle','running')")
        if tag is not None:
            clauses.append("attribution_tag=?")
            params.append(tag)
        if prefix is not None:
            clause, p_params = self.prefix_clause(prefix)
            clauses.append(clause)
            params.extend(p_params)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        if limit is not None:
            params.append(limit)
        workers = connection.execute(
            "SELECT id,name,provider,state,config_json,attribution_tag,workspace,"  # noqa: S608
            "created_at,updated_at,active_turn_id,provider_identity_json,"
            "context_tokens,context_window "
            f"FROM workers{where} ORDER BY created_at DESC,id DESC"
            + (" LIMIT ?" if limit is not None else ""),
            params,
        ).fetchall()
        cursors = {}
        for worker in workers:
            cursor_row = connection.execute(
                "SELECT id FROM events WHERE worker_id=? ORDER BY id DESC LIMIT 1",
                (worker["id"],),
            ).fetchone()
            cursors[worker["id"]] = cursor_row["id"] if cursor_row is not None else 0

        result = []
        for worker in workers:
            config = _load(worker["config_json"])
            provider_identity = _load(worker["provider_identity_json"])
            system_prompt = config.get("system_prompt")
            has_system_prompt = isinstance(system_prompt, str) and bool(system_prompt)
            result.append(
                {
                    "worker_id": worker["id"],
                    "name": worker["name"],
                    "provider": worker["provider"],
                    "state": worker["state"],
                    "model": config.get("model"),
                    "reasoning_effort": config.get("reasoning_effort"),
                    "has_system_prompt": has_system_prompt,
                    "system_prompt_chars": len(system_prompt) if has_system_prompt else 0,
                    "context_tokens": worker["context_tokens"],
                    "context_window": worker["context_window"],
                    "attribution_tag": worker["attribution_tag"],
                    "workspace": worker["workspace"],
                    "created_at": worker["created_at"],
                    "updated_at": worker["updated_at"],
                    "active_turn_id": worker["active_turn_id"],
                    "provider_pid": provider_identity.get("pid"),
                    "cursor": cursors.get(worker["id"], 0),
                }
            )
        return result

    def update_worker(self, worker_id: str, **changes: Any) -> Worker:
        # ``attribution_tag`` and the dispatcher columns are absent on purpose:
        # a worker keeps the tag and the dispatcher it was created with, so
        # reusing it cannot reassign its earlier work.
        allowed = {
            "state",
            "provider_session_id",
            "provider_identity",
            "active_turn_id",
            "process",
            "last_error",
            "config",
            "context_tokens",
            "context_window",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"unsupported worker fields: {sorted(unknown)}")
        columns: list[str] = []
        values: list[Any] = []
        for key, value in changes.items():
            json_fields = {"process", "last_error", "config", "provider_identity"}
            column = f"{key}_json" if key in json_fields else key
            columns.append(f"{column}=?")
            values.append(_json(value) if key in json_fields and value is not None else value)
        if not columns:
            return self.get_worker(worker_id)
        values.append(worker_id)
        with self.transaction(immediate=True) as connection:
            connection.execute(
                f"UPDATE workers SET {','.join(columns)},updated_at="  # noqa: S608
                "strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?",
                values,
            )
        return self.get_worker(worker_id)

    def accept_message(self, worker_id: str, mode: MessageMode, body: str) -> InboxMessage:
        message_id = str(uuid.uuid4())
        with self.transaction(immediate=True) as connection:
            connection.execute(
                "INSERT INTO inbox(id,worker_id,mode,body,state) VALUES(?,?,?,?,?)",
                (message_id, worker_id, mode, body, DeliveryState.ACCEPTED),
            )
            connection.execute(
                "INSERT INTO events(worker_id,message_id,kind,payload_json) VALUES(?,?,?,?)",
                (worker_id, message_id, "message.accepted", _json({"mode": mode})),
            )
        return self.get_message(message_id)

    def get_message(self, message_id: str) -> InboxMessage:
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT * FROM inbox WHERE id=?", (message_id,)).fetchone()
        if row is None:
            raise KeyError(f"message not found: {message_id}")
        return self._message(row)

    def pending_messages(self, worker_id: str | None = None) -> list[InboxMessage]:
        query = "SELECT * FROM inbox WHERE state IN ('accepted','queued')"
        params: tuple[str, ...] = ()
        if worker_id is not None:
            query += " AND worker_id=?"
            params = (worker_id,)
        query += " ORDER BY accepted_at,id"
        with closing(self._connect()) as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._message(row) for row in rows]

    def mark_delivering(self, message_id: str) -> InboxMessage:
        with self.transaction(immediate=True) as connection:
            cursor = connection.execute(
                "UPDATE inbox SET state=?,delivering_at="
                "strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=? "
                "AND state IN ('accepted','queued')",
                (DeliveryState.DELIVERING, message_id),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"message is not deliverable: {message_id}")
        return self.get_message(message_id)

    def finish_message(
        self,
        message_id: str,
        *,
        state: DeliveryState,
        result: DeliveryResult,
        provider_ack: JsonObject | None = None,
        error: JsonObject | None = None,
    ) -> InboxMessage:
        if state not in {
            DeliveryState.DELIVERED,
            DeliveryState.QUEUED,
            DeliveryState.FAILED,
            DeliveryState.AMBIGUOUS,
        }:
            raise ValueError(f"invalid terminal delivery state: {state}")
        with self.transaction(immediate=True) as connection:
            row = connection.execute(
                "SELECT worker_id FROM inbox WHERE id=?", (message_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"message not found: {message_id}")
            connection.execute(
                "UPDATE inbox SET state=?,result=?,provider_ack_json=?,error_json=?,delivered_at="
                "CASE WHEN ?='queued' THEN delivered_at "
                "ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END "
                "WHERE id=?",
                (
                    state,
                    result,
                    _json(provider_ack) if provider_ack is not None else None,
                    _json(error) if error is not None else None,
                    state,
                    message_id,
                ),
            )
            connection.execute(
                "INSERT INTO events(worker_id,message_id,kind,payload_json) VALUES(?,?,?,?)",
                (
                    row["worker_id"],
                    message_id,
                    f"delivery.{state}",
                    _json({"result": result, "provider_ack": provider_ack, "error": error}),
                ),
            )
        return self.get_message(message_id)

    def reconcile_delivering(self) -> list[InboxMessage]:
        """Make the crash boundary explicit without risking a duplicate submission."""
        reconciled_ids: list[str] = []
        with self.transaction(immediate=True) as connection:
            rows = connection.execute(
                "SELECT id,worker_id FROM inbox WHERE state='delivering'"
            ).fetchall()
            for row in rows:
                error = {
                    "code": "supervisor_restart",
                    "message": "provider acknowledgement is unknown",
                }
                connection.execute(
                    "UPDATE inbox SET state='ambiguous',result='ambiguous',"
                    "error_json=?,delivered_at="
                    "strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?",
                    (_json(error), row["id"]),
                )
                connection.execute(
                    "INSERT INTO events(worker_id,message_id,kind,payload_json) VALUES(?,?,?,?)",
                    (row["worker_id"], row["id"], "delivery.ambiguous", _json(error)),
                )
                reconciled_ids.append(row["id"])
        return [self.get_message(message_id) for message_id in reconciled_ids]

    def append_event(
        self,
        worker_id: str,
        kind: str,
        payload: JsonObject | None = None,
        message_id: str | None = None,
    ) -> Event:
        stored_payload = constrain_event_payload(payload or {})
        with self.transaction(immediate=True) as connection:
            cursor = connection.execute(
                "INSERT INTO events(worker_id,message_id,kind,payload_json) VALUES(?,?,?,?)",
                (worker_id, message_id, kind, _json(stored_payload)),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an event id")
            event_id = cursor.lastrowid
        return self.get_event(event_id)

    def get_event(self, event_id: int) -> Event:
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
        if row is None:
            raise KeyError(f"event not found: {event_id}")
        return self._event(row)

    def events(self, worker_id: str, *, after: int = 0, limit: int = 1000) -> list[Event]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM events WHERE worker_id=? AND id>? ORDER BY id LIMIT ?",
                (worker_id, after, limit),
            ).fetchall()
        return [self._event(row) for row in rows]

    def events_by_kind(
        self, worker_id: str, kinds: Collection[str], *, after: int = 0
    ) -> list[Event]:
        if not kinds:
            return []
        placeholders = ",".join("?" for _ in kinds)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"SELECT * FROM events WHERE worker_id=? AND id>? "  # noqa: S608
                f"AND kind IN ({placeholders}) ORDER BY id",
                (worker_id, after, *kinds),
            ).fetchall()
        return [self._event(row) for row in rows]

    def latest_event(self, worker_id: str, *, kind: str | None = None) -> Event | None:
        query = "SELECT * FROM events WHERE worker_id=?"
        params: tuple[str, ...]
        if kind is None:
            params = (worker_id,)
        else:
            query += " AND kind=?"
            params = (worker_id, kind)
        query += " ORDER BY id DESC LIMIT 1"
        with closing(self._connect()) as connection:
            row = connection.execute(query, params).fetchone()
        return self._event(row) if row is not None else None

    def messages(self, worker_id: str) -> list[InboxMessage]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM inbox WHERE worker_id=? ORDER BY accepted_at,id", (worker_id,)
            ).fetchall()
        return [self._message(row) for row in rows]

    def record_usage(
        self,
        worker_id: str,
        provider: Provider,
        observation: UsageObservation,
        *,
        event_id: int | None = None,
        message_id: str | None = None,
    ) -> UsageReport | None:
        """Persist one report, or return None when it was already recorded."""

        with self.transaction(immediate=True) as connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO usage_reports"
                "(worker_id,message_id,event_id,provider,scope,basis,report_key,"
                "counters_json,source_json) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    worker_id,
                    message_id,
                    event_id,
                    provider,
                    observation.scope,
                    observation.basis,
                    observation.report_key,
                    _json(observation.counters),
                    _json(observation.source),
                ),
            )
            report_id = cursor.lastrowid if cursor.rowcount == 1 else None
        if report_id is None:
            return None
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM usage_reports WHERE id=?", (report_id,)
            ).fetchone()
        return self._usage_report(row)

    def usage_reports(self, worker_id: str) -> list[UsageReport]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM usage_reports WHERE worker_id=? ORDER BY id", (worker_id,)
            ).fetchall()
        return [self._usage_report(row) for row in rows]

    def usage_totals(self, worker_id: str) -> JsonObject:
        """Per-worker totals plus how much of the worker's work they cover.

        Incremental reports add up. Cumulative reports are running counters, so
        only the newest one per key contributes; a resumed provider session that
        restarts its counter under a new key therefore adds beside the old one
        instead of replacing it. Turns that produced no report at all are
        counted rather than filled in with a guess.
        """

        reports = self.usage_reports(worker_id)
        counters: dict[str, int] = {}
        latest_cumulative: dict[str, UsageReport] = {}
        incremental = 0
        for report in reports:
            if report.basis is UsageBasis.CUMULATIVE:
                latest_cumulative[report.report_key] = report
                continue
            incremental += 1
            _add_counters(counters, report.counters)
        for report in latest_cumulative.values():
            _add_counters(counters, report.counters)
        observed, uncovered = self._turn_coverage(worker_id, reports)
        return {
            "counters": counters,
            "reports": {"incremental": incremental, "cumulative": len(latest_cumulative)},
            "turns": {"observed": observed, "without_usage": uncovered},
        }

    def _turn_coverage(self, worker_id: str, reports: list[UsageReport]) -> tuple[int, int]:
        """Count terminal turns, and those with no report since the last one."""

        placeholders = ",".join("?" for _ in TURN_TERMINAL_KINDS)
        with closing(self._connect()) as connection:
            terminals = [
                int(row["id"])
                for row in connection.execute(
                    f"SELECT id FROM events WHERE worker_id=? "  # noqa: S608
                    f"AND kind IN ({placeholders}) ORDER BY id",
                    (worker_id, *TURN_TERMINAL_KINDS),
                )
            ]
        report_events = sorted(report.event_id for report in reports if report.event_id is not None)
        uncovered = 0
        previous = 0
        index = 0
        for terminal in terminals:
            while index < len(report_events) and report_events[index] <= previous:
                index += 1
            if index >= len(report_events) or report_events[index] > terminal:
                uncovered += 1
            previous = terminal
        return len(terminals), uncovered

    @staticmethod
    def _usage_report(row: sqlite3.Row) -> UsageReport:
        return UsageReport(
            id=row["id"],
            worker_id=row["worker_id"],
            message_id=row["message_id"],
            event_id=row["event_id"],
            provider=Provider(row["provider"]),
            scope=UsageScope(row["scope"]),
            basis=UsageBasis(row["basis"]),
            report_key=row["report_key"],
            counters=_load(row["counters_json"]),
            source=_load(row["source_json"]),
            created_at=row["created_at"],
        )

    def set_budget(
        self,
        *,
        selector_kind: SelectorKind,
        selector_value: str,
        max_usd: float,
        provider: Provider | None = None,
    ) -> Budget:
        provider_key = str(provider) if provider is not None else ""
        budget_id = str(uuid.uuid4())
        with self.transaction(immediate=True) as connection:
            connection.execute(
                "INSERT INTO budgets(id,selector_kind,selector_value,provider,max_usd) "
                "VALUES(?,?,?,?,?) "
                "ON CONFLICT(selector_kind,selector_value,provider) DO UPDATE SET "
                "max_usd=excluded.max_usd, "
                "updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')",
                (budget_id, str(selector_kind), selector_value, provider_key, max_usd),
            )
            row = connection.execute(
                "SELECT * FROM budgets WHERE selector_kind=? AND selector_value=? AND provider=?",
                (str(selector_kind), selector_value, provider_key),
            ).fetchone()
        return self._budget(row)

    def list_budgets(
        self,
        *,
        selector_kind: SelectorKind | None = None,
        selector_value: str | None = None,
        provider: Provider | None = None,
    ) -> list[Budget]:
        clauses: list[str] = []
        params: list[Any] = []
        if selector_kind is not None:
            clauses.append("selector_kind=?")
            params.append(str(selector_kind))
        if selector_value is not None:
            clauses.append("selector_value=?")
            params.append(selector_value)
        if provider is not None:
            clauses.append("provider=?")
            params.append(str(provider))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"SELECT * FROM budgets{where} "  # noqa: S608
                "ORDER BY selector_kind,selector_value,provider",
                params,
            ).fetchall()
        return [self._budget(row) for row in rows]

    def clear_budget(
        self,
        *,
        selector_kind: SelectorKind,
        selector_value: str,
        provider: Provider | None = None,
    ) -> bool:
        provider_key = str(provider) if provider is not None else ""
        with self.transaction(immediate=True) as connection:
            deleted = connection.execute(
                "DELETE FROM budgets WHERE selector_kind=? AND selector_value=? AND provider=?",
                (str(selector_kind), selector_value, provider_key),
            ).rowcount
        return bool(deleted)

    @staticmethod
    def prefix_clause(prefix: str) -> tuple[str, list[Any]]:
        last_code = ord(prefix[-1])
        if last_code < 0x10FFFF:
            return "(name >= ? AND name < ?)", [prefix, prefix[:-1] + chr(last_code + 1)]
        return "substr(name, 1, ?) = ?", [len(prefix), prefix]

    def count_active_by_tag(self, tag: str) -> int:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM workers WHERE attribution_tag=? "
                "AND state IN ('idle','running')",
                (tag,),
            ).fetchone()
        return int(row[0])

    @staticmethod
    def fetch_usage_reports(
        connection: sqlite3.Connection,
        worker_ids: Collection[str],
        *,
        since_iso: str | None = None,
        until_iso: str | None = None,
    ) -> dict[str, list[sqlite3.Row]]:
        ids = list(worker_ids)
        if not ids:
            return {}
        grouped: dict[str, list[sqlite3.Row]] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            clauses = [f"worker_id IN ({placeholders})"]
            params: list[Any] = list(chunk)
            if since_iso is not None:
                clauses.append("created_at >= ?")
                params.append(since_iso)
            if until_iso is not None:
                clauses.append("created_at <= ?")
                params.append(until_iso)
            rows = connection.execute(
                "SELECT worker_id,basis,report_key,counters_json,created_at "  # noqa: S608
                f"FROM usage_reports WHERE {' AND '.join(clauses)} ORDER BY id",
                params,
            ).fetchall()
            for row in rows:
                grouped.setdefault(str(row["worker_id"]), []).append(row)
        return grouped

    def selector_workers(
        self,
        selector_kind: SelectorKind,
        selector_value: str,
        provider: Provider | None = None,
    ) -> list[sqlite3.Row]:
        clauses: list[str] = []
        params: list[Any] = []
        if selector_kind is SelectorKind.TAG:
            clauses.append("attribution_tag=?")
            params.append(selector_value)
        else:
            clause, p_params = self.prefix_clause(selector_value)
            clauses.append(clause)
            params.extend(p_params)
        if provider is not None:
            clauses.append("provider=?")
            params.append(str(provider))
        where = " AND ".join(clauses)
        with closing(self._connect()) as connection:
            return connection.execute(
                "SELECT id,name,provider,state,config_json,attribution_tag,"  # noqa: S608
                "provider_session_id,created_at,updated_at "
                f"FROM workers WHERE {where}",
                params,
            ).fetchall()

    def usage_reports_by_worker_ids(
        self, worker_ids: Collection[str]
    ) -> dict[str, list[sqlite3.Row]]:
        with closing(self._connect()) as connection:
            return self.fetch_usage_reports(connection, worker_ids)

    @staticmethod
    def _budget(row: sqlite3.Row) -> Budget:
        raw_provider = row["provider"]
        return Budget(
            id=row["id"],
            selector_kind=SelectorKind(row["selector_kind"]),
            selector_value=row["selector_value"],
            provider=Provider(raw_provider) if raw_provider else None,
            max_usd=float(row["max_usd"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _worker(row: sqlite3.Row) -> Worker:
        return Worker(
            id=row["id"],
            name=row["name"],
            provider=Provider(row["provider"]),
            workspace=row["workspace"],
            state=WorkerState(row["state"]),
            config=_load(row["config_json"]),
            attribution_tag=row["attribution_tag"],
            dispatcher_session_id=row["dispatcher_session_id"],
            dispatcher_session_kind=row["dispatcher_session_kind"],
            provider_session_id=row["provider_session_id"],
            provider_identity=_load(row["provider_identity_json"]),
            active_turn_id=row["active_turn_id"],
            process=_load(row["process_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_error=_load(row["last_error_json"]),
            context_tokens=row["context_tokens"],
            context_window=row["context_window"],
        )

    @staticmethod
    def _arm(row: sqlite3.Row) -> Arm:
        return Arm(
            id=row["id"],
            worker_id=row["worker_id"],
            argv=_load(row["argv_json"]),
            cwd=row["cwd"],
            deadline_at=row["deadline_at"],
            created_at=row["created_at"],
            state=row["state"],
            outcome=row["outcome"],
            outcome_json=_load(row["outcome_json"]),
            settled_at=row["settled_at"],
            attempt_started_at=row["attempt_started_at"],
            finished_at=row["finished_at"],
            exit_code=row["exit_code"],
            error_json=_load(row["error_json"]),
            output=row["output"],
            path=row["path"],
        )

    @staticmethod
    def _message(row: sqlite3.Row) -> InboxMessage:
        return InboxMessage(
            id=row["id"],
            worker_id=row["worker_id"],
            mode=MessageMode(row["mode"]),
            body=row["body"],
            state=DeliveryState(row["state"]),
            result=DeliveryResult(row["result"]) if row["result"] else None,
            provider_ack=_load(row["provider_ack_json"]),
            error=_load(row["error_json"]),
            accepted_at=row["accepted_at"],
            delivering_at=row["delivering_at"],
            delivered_at=row["delivered_at"],
        )

    @staticmethod
    def _event(row: sqlite3.Row) -> Event:
        return Event(
            id=row["id"],
            worker_id=row["worker_id"],
            message_id=row["message_id"],
            kind=row["kind"],
            payload=_load(row["payload_json"]),
            created_at=row["created_at"],
        )
