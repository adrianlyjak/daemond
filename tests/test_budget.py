from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from _helpers import StubFactory, run_cli_capture, start_test_daemon

from daemond.client import Client, ClientError
from daemond.daemon import daemon_info_path
from daemond.models import (
    BudgetExceeded,
    DeliveryResult,
    DeliveryState,
    MessageMode,
    Provider,
    UsageBasis,
    UsageScope,
    WorkerState,
)
from daemond.store import Store
from daemond.supervisor import Supervisor
from daemond.usage import UsageObservation
from daemond.usage_report import query_usage


@pytest.mark.asyncio
async def test_budget_enforcement_raise_prefix_interrupt_and_queued_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # gpt-6-astra: $10/M input, $50/M output -> 200k in + 20k out = $3.00.
    store = Store(tmp_path / "daemond.sqlite3")
    factory = StubFactory()
    sup = Supervisor(store, adapter_factory=factory)
    try:
        cap = await sup.budget_set(selector_kind="tag", selector_value="batch", max_usd=5.0)
        assert cap["max_usd"] == 5.0
        assert cap["exceeded"] is False

        await sup.spawn(
            name="w1",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"model": "gpt-6-astra"},
            prompt="one",
            attribution_tag="batch",
        )
        await factory.by_name["w1"].complete(tokens=(200_000, 20_000))

        await sup.spawn(
            name="w2",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"model": "gpt-6-astra"},
            prompt="two",
            attribution_tag="batch",
        )
        # Queue two --mode next messages while under budget, then let turn exhaust the cap:
        # both queued messages must fail cleanly instead of leaving the second stuck.
        q1 = await sup.send("w2", "queued-1", MessageMode.NEXT)
        q2 = await sup.send("w2", "queued-2", MessageMode.NEXT)
        assert q1.state is DeliveryState.QUEUED
        assert q2.state is DeliveryState.QUEUED

        await factory.by_name["w2"].emit_usage(200_000, 20_000)
        assert (await sup.send("w2", "nudge", MessageMode.STEER)).result is (
            DeliveryResult.ACTIVE_TURN_STEER
        )
        with pytest.raises(BudgetExceeded):
            await sup.send("w2", "restart", MessageMode.INTERRUPT)

        class _NoSteer:
            live_steer = False

        factory.by_name["w2"].capabilities = _NoSteer()
        with pytest.raises(BudgetExceeded):
            await sup.send("w2", "queued", MessageMode.AUTO)

        await factory.by_name["w2"].complete()
        for _ in range(50):
            if not store.pending_messages(store.get_worker("w2").id):
                break
            await asyncio.sleep(0.01)
        assert store.pending_messages(store.get_worker("w2").id) == []
        assert store.get_message(q1.id).state is DeliveryState.FAILED
        assert store.get_message(q2.id).state is DeliveryState.FAILED

        # Third spawn and new-turn send refused with zero leaked rows; raising cap unblocks.
        with pytest.raises(BudgetExceeded) as err:
            await sup.spawn(
                name="w3",
                provider=Provider.CODEX,
                workspace=str(tmp_path),
                config={"model": "gpt-6-astra"},
                prompt="three",
                attribution_tag="batch",
            )
        assert err.value.code == "budget_exceeded"
        assert [w.name for w in store.list_workers()] == ["w1", "w2"]
        with pytest.raises(BudgetExceeded):
            await sup.send("w1", "again", MessageMode.AUTO)

        # Interrupt re-checks budget AFTER cancellation records final usage and drains
        # any queued --mode next follow-ups even though the worker is now INTERRUPTED.
        await sup.budget_set(selector_kind="tag", selector_value="batch", max_usd=8.0)
        await sup.send("w1", "turn-2", MessageMode.AUTO)
        q_int = await sup.send("w1", "queued-before-interrupt", MessageMode.NEXT)
        assert q_int.state is DeliveryState.QUEUED
        factory.by_name["w1"].interrupt_tokens = (300_000, 0)  # +$3 -> $9 >= $8
        interrupted = await sup.send("w1", "replacement", MessageMode.INTERRUPT)
        assert interrupted.result is DeliveryResult.FAILED
        assert interrupted.error
        assert interrupted.error["code"] == "budget_exceeded"
        assert store.pending_messages(store.get_worker("w1").id) == []
        assert store.get_message(q_int.id).state is DeliveryState.FAILED

        # Fork whose budget crosses mid-fork cleans up the unstarted forked worker.
        await sup.budget_set(selector_kind="tag", selector_value="batch", max_usd=10.0)

        async def _fork_and_lower(
            self: Any, source_session_id: str, *, send_system_prompt: bool = False
        ) -> dict[str, Any]:
            del source_session_id, send_system_prompt
            await sup.budget_set(selector_kind="tag", selector_value="batch", max_usd=8.0)
            return {"provider_session_id": f"forked-{self.worker.name}"}

        monkeypatch.setattr(type(factory.by_name["w1"]), "fork", _fork_and_lower)
        with pytest.raises(BudgetExceeded):
            await sup.fork(
                source="w1", name="w1-fork", prompt="over-on-fork", attribution_tag="batch"
            )
        assert [w.name for w in store.list_workers()] == ["w1", "w2"]

        # Case-sensitive prefix cap + unpriced_workers reporting.
        await sup.budget_set(selector_kind="prefix", selector_value="stage-", max_usd=2.0)
        for name in ("Stage-1", "stage-1"):
            await sup.spawn(
                name=name,
                provider=Provider.CODEX,
                workspace=str(tmp_path),
                config={"model": "gpt-6-astra"},
                prompt="go",
            )
            await factory.by_name[name].complete(tokens=(300_000, 0))
        with pytest.raises(BudgetExceeded):
            await sup.spawn(
                name="stage-2",
                provider=Provider.CODEX,
                workspace=str(tmp_path),
                config={"model": "gpt-6-astra"},
                prompt="blocked",
            )

        await sup.spawn(
            name="u1",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"model": "unknown-model"},
            attribution_tag="unpriced",
        )
        assert (await sup.budget_set(selector_kind="tag", selector_value="unpriced", max_usd=5.0))[
            "unpriced_workers"
        ] == 1
    finally:
        await sup.close()


@pytest.mark.asyncio
async def test_provider_scoped_bare_rollout_and_stop_preserves_model(tmp_path: Path) -> None:
    db_path = tmp_path / "daemond.sqlite3"
    sessions_dir = tmp_path / "bare-codex-sessions"
    store = Store(db_path)
    factory = StubFactory()
    sup = Supervisor(store, adapter_factory=factory, codex_sessions_dir=sessions_dir)
    try:
        await sup.budget_set(
            selector_kind="tag", selector_value="pool", provider="agy", max_usd=2.0
        )
        await sup.spawn(
            name="agy-1",
            provider=Provider.AGY,
            workspace=str(tmp_path),
            config={"model": "gemini-4-neon", "bare": True},
            prompt="work",
            attribution_tag="pool",
        )
        await factory.by_name["agy-1"].complete(tokens=(1_000_000, 0))
        with pytest.raises(BudgetExceeded) as err:
            await sup.spawn(
                name="agy-2",
                provider=Provider.AGY,
                workspace=str(tmp_path),
                config={"model": "gemini-4-neon", "bare": True},
                prompt="blocked",
                attribution_tag="pool",
            )
        assert err.value.provider is Provider.AGY

        # Codex worker WITHOUT explicit --model gets its model from rollout; stopping it
        # changes updated_at and must still keep rollout-derived pricing enforced.
        codex = await sup.spawn(
            name="codex-1",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"bare": True},
            prompt="in-flight",
            attribution_tag="pool",
        )
        # Budget check BEFORE rollout exists, then rollout appears and turn finishes
        # without ACP usage: SpendCache must rediscover the rollout on worker refresh.
        await sup.budget_set(
            selector_kind="tag", selector_value="pool", provider="codex", max_usd=4.0
        )
        now = datetime.now(UTC)
        day_dir = sessions_dir / f"{now.year:04d}" / f"{now.month:02d}" / f"{now.day:02d}"
        day_dir.mkdir(parents=True, exist_ok=True)
        sid = codex["worker"]["provider_session_id"]
        rollout_path = day_dir / f"rollout-2026-01-01T00-00-00-{sid}.jsonl"

        def _write_rollout(tokens: int) -> None:
            rollout_path.write_text(
                "\n".join(
                    [
                        json.dumps({"type": "turn_context", "payload": {"model": "gpt-6-astra"}}),
                        json.dumps(
                            {
                                "type": "event_msg",
                                "payload": {
                                    "type": "token_count",
                                    "info": {
                                        "total_token_usage": {
                                            "input_tokens": tokens,
                                            "cached_input_tokens": 0,
                                            "output_tokens": 0,
                                            "reasoning_output_tokens": 0,
                                            "total_tokens": tokens,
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

        _write_rollout(500_000)
        await factory.by_name["codex-1"].complete()
        with pytest.raises(BudgetExceeded) as c_err:
            await sup.spawn(
                name="codex-2",
                provider=Provider.CODEX,
                workspace=str(tmp_path),
                config={"bare": True},
                prompt="blocked",
                attribution_tag="pool",
            )
        assert c_err.value.spent_usd == pytest.approx(5.0, abs=0.001)

        # Equal recorded ACP tokens (usage_usd wins over rollout_usd), warm cache, then stop:
        # updated_at changes on same session and MUST keep rollout-derived model pricing.
        await factory.by_name["codex-1"].emit_usage(500_000, 0)
        await sup.budget_list()
        await sup.stop("codex-1")
        with pytest.raises(BudgetExceeded) as s_err:
            await sup.spawn(
                name="codex-2",
                provider=Provider.CODEX,
                workspace=str(tmp_path),
                config={"bare": True},
                prompt="still-blocked",
                attribution_tag="pool",
            )
        assert s_err.value.spent_usd == pytest.approx(5.0, abs=0.001)

        # When rollout exceeds recorded tokens, set-model re-prices the cached rollout.
        _write_rollout(600_000)
        await sup.budget_list()
        await sup.set_model("codex-1", model="gpt-6-luna")
        budgets = (await sup.budget_list())["budgets"]
        assert isinstance(budgets, list)
        codex_budget = next(
            b for b in budgets if isinstance(b, dict) and b.get("provider") == "codex"
        )
        assert codex_budget["exceeded"] is False
        assert codex_budget["spent_usd"] == pytest.approx(0.06, abs=0.001)
        report = query_usage(db_path, tag="pool", provider="codex", codex_sessions_dir=sessions_dir)
        assert report["totals"]["estimated_api_usd"] == pytest.approx(0.06, abs=0.001)
    finally:
        await sup.close()


@pytest.mark.asyncio
async def test_budget_survives_restart_and_caches_hundreds_of_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "daemond.sqlite3"
    store1 = Store(db_path)
    sup1 = Supervisor(store1, adapter_factory=StubFactory())
    await sup1.initialize()
    await sup1.budget_set(selector_kind="tag", selector_value="perf", max_usd=50.0)
    for idx in range(300):
        w = store1.create_worker(
            name=f"hist-{idx:04d}",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"model": "gpt-6-astra"},
            attribution_tag="perf",
        )
        store1.record_usage(
            w.id,
            Provider.CODEX,
            UsageObservation(
                scope=UsageScope.TURN,
                basis=UsageBasis.INCREMENTAL,
                report_key=f"turn-{idx}",
                counters={"input_tokens": 1_000, "output_tokens": 0},
                source={},
            ),
        )
        store1.update_worker(w.id, state=WorkerState.STOPPED)
    await sup1.close()

    store2 = Store(db_path)
    sup2 = Supervisor(store2, adapter_factory=StubFactory())
    try:
        await sup2.initialize()
        listed = (await sup2.budget_list())["budgets"]
        assert len(listed) == 1
        assert listed[0]["spent_usd"] == pytest.approx(3.0, abs=0.001)

        fetched_counts: list[int] = []
        original_fetch = store2.usage_reports_by_worker_ids

        def spy_fetch(worker_ids: Any) -> Any:
            ids = list(worker_ids)
            fetched_counts.append(len(ids))
            return original_fetch(ids)

        monkeypatch.setattr(store2, "usage_reports_by_worker_ids", spy_fetch)
        t0 = time.perf_counter()
        for idx in range(20):
            await sup2.spawn(
                name=f"live-{idx:02d}",
                provider=Provider.CODEX,
                workspace=str(tmp_path),
                config={"model": "gpt-6-astra"},
                attribution_tag="perf",
            )
        assert all(count <= 1 for count in fetched_counts)
        assert (time.perf_counter() - t0) * 1000.0 / 20.0 < 50.0
    finally:
        await sup2.close()


@pytest.mark.asyncio
async def test_cli_budget_exit_code_and_version_skew(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from daemond import client as client_module

    factory = StubFactory()
    daemon, serve_task, store = await start_test_daemon(tmp_path, factory)
    try:
        code, payload = await asyncio.to_thread(
            run_cli_capture, tmp_path, capsys, "budget", "set", "--tag", "cli", "--usd", "2.0"
        )
        assert code == 0
        assert payload["result"]["max_usd"] == 2.0

        code, _ = await asyncio.to_thread(
            run_cli_capture,
            tmp_path,
            capsys,
            "spawn",
            "--name",
            "c1",
            "--provider",
            "codex",
            "--cwd",
            str(tmp_path),
            "--model",
            "gpt-6-astra",
            "--tag",
            "cli",
            "go",
        )
        assert code == 0
        await factory.by_name["c1"].complete(tokens=(300_000, 0))

        code, payload = await asyncio.to_thread(
            run_cli_capture,
            tmp_path,
            capsys,
            "spawn",
            "--name",
            "c2",
            "--provider",
            "codex",
            "--cwd",
            str(tmp_path),
            "--model",
            "gpt-6-astra",
            "--tag",
            "cli",
            "over",
        )
        assert code == 3
        assert payload["error"]["code"] == "budget_exceeded"

        code, payload = await asyncio.to_thread(
            run_cli_capture, tmp_path, capsys, "budget", "clear", "--tag", "cli"
        )
        assert code == 0
        assert payload["result"]["cleared"] is True

        store.update_worker(store.get_worker("c1").id, state=WorkerState.RUNNING)
        daemon_info_path(tmp_path).write_text(
            json.dumps({"version": "0.12.0", "pid": os.getpid()}), encoding="utf-8"
        )
        monkeypatch.setattr(client_module, "__version__", "0.13.0")
        with pytest.raises(ClientError) as skew:
            await Client(tmp_path).request(
                "budget_set", {"selector_kind": "tag", "selector_value": "t", "max_usd": 5.0}
            )
        assert skew.value.code == "daemon_version_skew"
    finally:
        await daemon.dispatch("shutdown", {})
        await serve_task
