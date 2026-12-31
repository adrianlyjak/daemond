from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from _helpers import StubAdapter, StubFactory, run_cli_capture, start_test_daemon

from daemond.client import Client, ClientError
from daemond.daemon import daemon_info_path
from daemond.models import (
    LimitExceeded,
    MessageMode,
    Provider,
    WorkerState,
)
from daemond.store import Store
from daemond.supervisor import Supervisor


def _make_arm_script(path: Path, log_file: Path) -> Path:
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, os\n"
        f"with open({str(log_file)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({\n"
        "        'worker': os.environ.get('DAEMOND_WORKER'),\n"
        "        'outcome': os.environ.get('DAEMOND_OUTCOME'),\n"
        "        'tag': os.environ.get('DAEMOND_TAG'),\n"
        "    }) + '\\n')\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


async def _wait_for(predicate: Any, *, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met before timeout")


@pytest.mark.asyncio
async def test_status_filters_by_tag_and_case_sensitive_prefix(tmp_path: Path) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    sup = Supervisor(store, adapter_factory=StubFactory())
    try:
        for name, tag, stopped in (
            ("stage-a", "run-1", False),
            ("stage-b", "run-1", True),
            ("Stage-c", "run-1", False),
            ("stage-d", "run-2", False),
        ):
            w = store.create_worker(
                name=name, provider=Provider.CODEX, workspace=str(tmp_path), attribution_tag=tag
            )
            if stopped:
                store.update_worker(w.id, state=WorkerState.STOPPED)

        by_tag = await sup.status(tag="run-1")
        assert {row["name"] for row in by_tag["workers"]} == {"stage-a", "Stage-c"}
        assert by_tag["omitted_terminal"] == {"stopped": 1}

        by_prefix = await sup.status(prefix="stage-")
        assert {row["name"] for row in by_prefix["workers"]} == {"stage-a", "stage-d"}
        assert by_prefix["omitted_terminal"] == {"stopped": 1}

        both = await sup.status(tag="run-1", prefix="stage-", include_all=True)
        assert {row["name"] for row in both["workers"]} == {"stage-a", "stage-b"}
        assert both["omitted_terminal"] == {}

        with pytest.raises(ValueError, match="only valid when listing"):
            await sup.status("stage-a", tag="run-1")
    finally:
        await sup.close()


@pytest.mark.asyncio
async def test_max_active_stop_on_finish_arm_tag_queued_reject_and_restart(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "daemond.sqlite3"
    store = Store(db_path)
    factory = StubFactory()
    sup = Supervisor(store, adapter_factory=factory)
    arm_log = tmp_path / "arm.jsonl"
    arm_script = _make_arm_script(tmp_path / "hook.py", arm_log)
    try:
        with pytest.raises(ValueError, match="--max-active requires --tag"):
            await sup.spawn(
                name="no-tag", provider=Provider.CODEX, workspace=str(tmp_path), max_active=1
            )

        await sup.spawn(
            name="w1",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"stop_on_finish": True},
            prompt="one",
            attribution_tag="cohort-a",
            max_active=1,
            arm={"argv": [str(arm_script)], "cwd": str(tmp_path), "deadline": 10.0},
        )
        with pytest.raises(LimitExceeded) as err:
            await sup.spawn(
                name="w2",
                provider=Provider.CODEX,
                workspace=str(tmp_path),
                prompt="two",
                attribution_tag="cohort-a",
                max_active=1,
            )
        assert err.value.code == "limit_exceeded"
        assert [w.name for w in store.list_workers()] == ["w1"]

        await factory.by_name["w1"].complete(reply="done")
        await _wait_for(lambda: store.get_worker("w1").state is WorkerState.STOPPED)
        await _wait_for(lambda: arm_log.exists() and len(arm_log.read_text().splitlines()) == 1)
        assert json.loads(arm_log.read_text().splitlines()[0]) == {
            "worker": "w1",
            "outcome": "completed",
            "tag": "cohort-a",
        }
        assert factory.by_name["w1"].stopped is True

        # Queued follow-up rejected by budget must still auto-stop and fire arm with completed.
        await sup.budget_set(selector_kind="tag", selector_value="cohort-b", max_usd=2.0)
        await sup.spawn(
            name="w2",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"model": "gpt-6-astra", "stop_on_finish": True},
            prompt="turn-1",
            attribution_tag="cohort-b",
            arm={"argv": [str(arm_script)], "cwd": str(tmp_path), "deadline": 10.0},
        )
        await sup.send("w2", "over-budget-next", MessageMode.NEXT)
        await factory.by_name["w2"].complete(tokens=(300_000, 0))
        await _wait_for(lambda: store.get_worker("w2").state is WorkerState.STOPPED)
        await _wait_for(lambda: len(arm_log.read_text().splitlines()) == 2)
        assert json.loads(arm_log.read_text().splitlines()[1]) == {
            "worker": "w2",
            "outcome": "completed",
            "tag": "cohort-b",
        }
    finally:
        await sup.close()

    # Daemon restart with an idle completed stop_on_finish worker finishes auto-stop cleanly.
    w3 = store.create_worker(
        name="w3",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        config={"stop_on_finish": True},
        attribution_tag="cohort-c",
    )
    store.append_event(w3.id, "turn.completed", {"active_turn_id": "t1"})
    sup2 = Supervisor(Store(db_path), adapter_factory=StubFactory())
    try:
        await sup2.initialize()
        await _wait_for(lambda: sup2.store.get_worker("w3").state is WorkerState.STOPPED)
    finally:
        await sup2.close()


@pytest.mark.asyncio
async def test_spawn_wait_outcome_usage_send_timeout_and_acp_cancel_usage(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "daemond.sqlite3")
    fast_factory = StubFactory(auto_reply="FINAL ANSWER", auto_tokens=(100_000, 10_000))
    sup = Supervisor(store, adapter_factory=fast_factory)
    try:
        res = await sup.spawn(
            name="oneshot",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"model": "gpt-6-astra", "stop_on_finish": True},
            prompt="run",
            attribution_tag="doc-1",
            wait=True,
            timeout=5.0,
        )
        assert res["outcome"] == "completed"
        assert res["timed_out"] is False
        assert res["final_message"] == "FINAL ANSWER"
        assert res["worker"]["state"] == "stopped"
        assert res["usage"]["new_input_tokens"] == 100_000
        assert res["usage"]["estimated_api_usd"] == pytest.approx(1.5, abs=0.001)
    finally:
        await sup.close()

    # Timeout during slow initial send() enforces the same end-to-end deadline.
    class _SlowStartAdapter(StubAdapter):
        async def start(self, message: Any) -> Any:
            await asyncio.sleep(5.0)
            return await super().start(message)

    class _SlowStartFactory(StubFactory):
        def create(self, worker: Any, event_sink: Any) -> StubAdapter:
            adapter = _SlowStartAdapter(worker=worker, event_sink=event_sink)
            self.by_name[worker.name] = adapter
            return adapter

    slow_factory = _SlowStartFactory()
    sup2 = Supervisor(store, adapter_factory=slow_factory)
    try:
        timed = await sup2.spawn(
            name="slow-init",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            prompt="hang",
            wait=True,
            timeout=0.08,
        )
        assert timed["outcome"] == "timed_out"
        assert timed["timed_out"] is True
        assert timed["worker"]["state"] == "stopped"
        assert store.pending_delivery_count(timed["worker"]["id"]) == 0
    finally:
        await sup2.close()


@pytest.mark.asyncio
async def test_cli_exit_code_4_status_filters_and_version_skew(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from daemond import client as client_module

    daemon, serve_task, _store = await start_test_daemon(tmp_path, StubFactory())
    try:
        code, _ = await asyncio.to_thread(
            run_cli_capture,
            tmp_path,
            capsys,
            "spawn",
            "--name",
            "p-1",
            "--provider",
            "codex",
            "--cwd",
            str(tmp_path),
            "--tag",
            "t1",
            "--max-active",
            "1",
            "go",
        )
        assert code == 0

        code, payload = await asyncio.to_thread(
            run_cli_capture,
            tmp_path,
            capsys,
            "spawn",
            "--name",
            "p-2",
            "--provider",
            "codex",
            "--cwd",
            str(tmp_path),
            "--tag",
            "t1",
            "--max-active",
            "1",
            "go",
        )
        assert code == 4
        assert payload["error"]["code"] == "limit_exceeded"

        code, status_res = await asyncio.to_thread(
            run_cli_capture, tmp_path, capsys, "status", "--tag", "t1", "--prefix", "p-"
        )
        assert code == 0
        assert [row["name"] for row in status_res["result"]["workers"]] == ["p-1"]

        daemon_info_path(tmp_path).write_text(
            json.dumps({"version": "0.12.0", "pid": os.getpid()}), encoding="utf-8"
        )
        monkeypatch.setattr(client_module, "__version__", "0.13.0")
        client = Client(tmp_path)
        for op, params in (
            ("status", {"reference": None, "state": None, "tag": "t1"}),
            (
                "spawn",
                {
                    "name": "x1",
                    "provider": "codex",
                    "workspace": str(tmp_path),
                    "config": {"stop_on_finish": True},
                },
            ),
            (
                "spawn",
                {"name": "x2", "provider": "codex", "workspace": str(tmp_path), "max_active": 1},
            ),
            (
                "spawn",
                {
                    "name": "x3",
                    "provider": "codex",
                    "workspace": str(tmp_path),
                    "prompt": "hi",
                    "wait": True,
                },
            ),
        ):
            with pytest.raises(ClientError) as skew:
                await client.request(op, params)
            assert skew.value.code == "daemon_version_skew"
    finally:
        await daemon.dispatch("shutdown", {})
        await serve_task
