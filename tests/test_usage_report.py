from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from daemond.cli import main as cli_main
from daemond.models import Provider, UsageBasis, UsageScope, WorkerState
from daemond.store import Store
from daemond.usage import UsageObservation
from daemond.usage_report import format_usage_table, query_usage


def _seed_store(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    db = tmp_path / "daemond.sqlite3"
    store = Store(db)
    w_codex = store.create_worker(
        name="crew-wave-b1",
        provider=Provider.CODEX,
        workspace="/work",
        config={"model": "gpt-6.3-astra", "reasoning_effort": "high"},
        attribution_tag="wave1",
    )
    w_agy = store.create_worker(
        name="crew-wave-aud1",
        provider=Provider.AGY,
        workspace="/work",
        config={"model": "gemini-4-neon-high"},
        attribution_tag="wave1",
    )
    w_other = store.create_worker(
        name="other-worker",
        provider=Provider.CLAUDE,
        workspace="/work",
        config={"model": "opus"},
        attribution_tag="other",
    )

    with sqlite3.connect(db) as con:
        con.execute(
            "UPDATE workers SET state=?, provider_session_id=?, created_at=?, updated_at=? "
            "WHERE id=?",
            (
                WorkerState.RUNNING.value,
                "01a2c2f9-1111-7000-8000-000000000001",
                "2026-12-29T18:00:00.000Z",
                "2026-12-29T18:30:00.000Z",
                w_codex.id,
            ),
        )
        con.execute(
            "UPDATE workers SET state=?, created_at=?, updated_at=? WHERE id=?",
            (
                WorkerState.IDLE.value,
                "2026-12-29T18:05:00.000Z",
                "2026-12-29T18:25:00.000Z",
                w_agy.id,
            ),
        )
        con.execute(
            "UPDATE workers SET state=?, created_at=?, updated_at=? WHERE id=?",
            (
                WorkerState.IDLE.value,
                "2026-12-28T10:00:00.000Z",
                "2026-12-28T10:15:00.000Z",
                w_other.id,
            ),
        )

    store.record_usage(
        w_codex.id,
        Provider.CODEX,
        UsageObservation(
            scope=UsageScope.TURN,
            basis=UsageBasis.INCREMENTAL,
            report_key="acp:t1",
            counters={
                "input_tokens": 500_000,
                "cached_input_tokens": 20_000_000,
                "cache_write_input_tokens": 0,
                "output_tokens": 50_000,
                "reasoning_output_tokens": 10_000,
                "total_tokens": 20_550_000,
            },
            source={"provider_event": "acp/turn_usage"},
        ),
    )
    store.record_usage(
        w_agy.id,
        Provider.AGY,
        UsageObservation(
            scope=UsageScope.TURN,
            basis=UsageBasis.INCREMENTAL,
            report_key="acp:t2",
            counters={
                "input_tokens": 200_000,
                "cached_input_tokens": 2_000_000,
                "cache_write_input_tokens": 0,
                "output_tokens": 40_000,
                "reasoning_output_tokens": 15_000,
                "total_tokens": 2_240_000,
            },
            source={"provider_event": "acp/turn_usage"},
        ),
    )
    store.record_usage(
        w_other.id,
        Provider.CLAUDE,
        UsageObservation(
            scope=UsageScope.TURN,
            basis=UsageBasis.INCREMENTAL,
            report_key="acp:t3",
            counters={
                "input_tokens": 10_000,
                "cached_input_tokens": 1_000_000,
                "cache_write_input_tokens": 100_000,
                "output_tokens": 20_000,
                "total_tokens": 1_130_000,
            },
            source={"provider_event": "acp/turn_usage"},
        ),
    )
    with sqlite3.connect(db) as con:
        con.execute(
            "UPDATE usage_reports SET created_at='2026-12-29T18:20:00.000Z' "
            "WHERE worker_id IN (?,?)",
            (w_codex.id, w_agy.id),
        )
        con.execute(
            "UPDATE usage_reports SET created_at='2026-12-28T10:10:00.000Z' WHERE worker_id=?",
            (w_other.id,),
        )
    return db, {"codex": w_codex.id, "agy": w_agy.id, "other": w_other.id}


def test_prefix_rollup_prices_and_splits_by_model_and_effort(tmp_path: Path) -> None:
    db, _ = _seed_store(tmp_path)
    now = datetime(2026, 12, 29, 19, 0, 0, tzinfo=UTC)
    report = query_usage(
        db,
        prefixes=["crew-wave-"],
        include_rollout=False,
        codex_usd_per_point=20.0,
        now=now,
    )

    assert report["totals"]["workers"] == 2
    assert report["totals"]["turns"] == 2
    assert report["totals"]["new_input_tokens"] == 700_000
    assert report["totals"]["cached_input_tokens"] == 22_000_000
    assert report["totals"]["output_tokens"] == 90_000
    assert report["totals"]["reasoning_output_tokens"] == 25_000
    # codex: 0.5M*8 + 20M*0.4 + 0.05M*40 = 4 + 8 + 2 = $14.00 => 0.70 pts at $20/pt
    # agy (gemini-4-neon): 0.2M*3 + 2M*0.15 + 0.04M*15 = 0.6 + 0.3 + 0.6 = $1.50 => None codex pts
    assert report["codex_totals"]["estimated_api_usd"] == 14.0
    assert report["codex_totals"]["estimated_codex_weekly_points"] == 0.7
    assert report["codex_totals"]["cached_input_usd_share"] == round(8.0 / 14.0, 4)
    assert report["totals"]["estimated_api_usd"] == 15.5
    assert report["totals"]["estimated_codex_weekly_points"] == 0.7

    groups = report["by_provider_model_effort"]
    assert [(g["provider"], g["model"], g["reasoning_effort"]) for g in groups] == [
        ("codex", "gpt-6.3-astra", "high"),
        ("agy", "gemini-4-neon-high", None),
    ]
    assert groups[0]["estimated_codex_weekly_points"] == 0.7
    assert groups[1]["estimated_codex_weekly_points"] is None

    # Running worker wall time extends to `now` (60m); idle worker ends at updated_at (20m).
    by_name = {w["name"]: w for w in report["workers"]}
    assert by_name["crew-wave-b1"]["wall_seconds"] == 3600.0
    assert by_name["crew-wave-aud1"]["wall_seconds"] == 1200.0


def test_codex_rollout_adds_inflight_tokens_and_account_window(tmp_path: Path) -> None:
    db, _ = _seed_store(tmp_path)
    sessions_dir = tmp_path / "codex_sessions"
    day_dir = sessions_dir / "2026" / "12" / "29"
    day_dir.mkdir(parents=True)
    rollout = day_dir / "rollout-2026-12-29T18-00-01-01a2c2f9-1111-7000-8000-000000000001.jsonl"
    rollout.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-12-29T18:00:05.000Z",
                        "type": "turn_context",
                        "payload": {"model": "gpt-6.3-astra", "effort": "high"},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-12-29T18:10:00.000Z",
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {
                                    "input_tokens": 20_500_000,
                                    "cached_input_tokens": 20_000_000,
                                    "output_tokens": 50_000,
                                    "reasoning_output_tokens": 10_000,
                                }
                            },
                            "rate_limits": {
                                "primary": {
                                    "used_percent": 42.0,
                                    "window_minutes": 10080,
                                    "resets_at": 1799105406,
                                }
                            },
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-12-29T18:45:00.000Z",
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {
                                    "input_tokens": 31_000_000,
                                    "cached_input_tokens": 30_000_000,
                                    "output_tokens": 100_000,
                                    "reasoning_output_tokens": 20_000,
                                }
                            },
                            "rate_limits": {
                                "primary": {
                                    "used_percent": 45.0,
                                    "window_minutes": 10080,
                                    "resets_at": 1799105406,
                                }
                            },
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = query_usage(
        db,
        prefixes=["crew-wave-b"],
        include_rollout=True,
        codex_sessions_dir=sessions_dir,
        now=datetime(2026, 12, 29, 19, 0, 0, tzinfo=UTC),
    )
    worker = report["workers"][0]
    assert worker["token_source"] == "usage_reports+rollout_live"
    assert worker["new_input_tokens"] == 1_000_000
    assert worker["cached_input_tokens"] == 30_000_000
    assert worker["output_tokens"] == 100_000
    # 1M*8 + 30M*0.4 + 0.1M*40 = 8 + 12 + 4 = $24.00 => 1.20 pts
    assert worker["estimated_api_usd"] == 24.0
    assert worker["estimated_codex_weekly_points"] == 1.2
    assert worker["codex_rate_limit_window"]["account_delta_percent"] == 3.0
    assert report["codex_account_windows"] == [
        {
            "resets_at": 1799105406,
            "account_first_used_percent": 42.0,
            "account_last_used_percent": 45.0,
            "account_delta_percent": 3.0,
            "workers_observed": 1,
            "scope": "account_wide_concurrent",
        }
    ]


def test_cli_usage_emits_json_and_table_without_daemon(tmp_path: Path, capsys) -> None:
    _seed_store(tmp_path)
    code = cli_main(
        [
            "--state-dir",
            str(tmp_path),
            "usage",
            "--prefix",
            "crew-wave-",
            "--no-rollout",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["result"]["totals"]["workers"] == 2

    code_tbl = cli_main(
        [
            "--state-dir",
            str(tmp_path),
            "usage",
            "--prefix",
            "crew-wave-",
            "--no-rollout",
            "--table",
        ]
    )
    assert code_tbl == 0
    table = capsys.readouterr().out
    assert "gpt-6.3-astra" in table
    assert "gemini-4-neon-high" in table
    assert format_usage_table(payload["result"]) == table.strip()


def test_since_relative_and_iso_filter_excludes_old_workers(tmp_path: Path) -> None:
    db, _ = _seed_store(tmp_path)
    now = datetime(2026, 12, 29, 19, 0, 0, tzinfo=UTC)
    report = query_usage(db, since="2h", include_rollout=False, now=now)
    names = {w["name"] for w in report["workers"]}
    assert names == {"crew-wave-b1", "crew-wave-aud1"}
