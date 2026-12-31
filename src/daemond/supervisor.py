from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
import os
import signal
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .models import (
    Arm,
    Budget,
    BudgetExceeded,
    DeliveryAck,
    DeliveryResult,
    DeliveryState,
    Event,
    InboxMessage,
    JsonObject,
    LimitExceeded,
    MessageMode,
    Provider,
    SelectorKind,
    Worker,
    WorkerState,
    attribution_record,
    provider_failure_message,
    subprocess_path,
    validated_attribution_tag,
    validated_config,
    validated_selector,
)
from .protocol import MAX_RESULT_BYTES, AdapterFactory, ProviderError, encode_frame
from .store import Store
from .usage import usage_observation
from .usage_report import SpendCache, query_usage

TERMINAL_EVENT_KINDS = {
    "turn.completed": "completed",
    "turn.failed": "failed",
    "turn.interrupted": "interrupted",
    "provider.failure": "failed",
    "provider.connection.failed": "failed",
    "provider.exited": "failed",
}

DEFAULT_IDLE_TIMEOUT_SECONDS = 300.0
LIVENESS_POLL_SECONDS = 2.0
ARM_COMMAND_TIMEOUT_SECONDS = 60.0
DEFAULT_ARM_DEADLINE_SECONDS = 7200.0
DEFAULT_ARM_HISTORY_LIMIT = 100


def _require_body(body: str) -> None:
    if not body:
        raise ValueError("message must not be empty")


class Supervisor:
    def __init__(
        self,
        store: Store,
        adapter_factory: AdapterFactory | Callable[..., Any] | None = None,
        *,
        idle_provider_lease: float = 5.0,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
        state_dir: Path | None = None,
        codex_sessions_dir: Path | None = None,
    ):
        self.store = store
        self.adapter_factory = adapter_factory
        self.state_dir = state_dir
        self._codex_sessions_dir = codex_sessions_dir
        self._locks: dict[str, asyncio.Lock] = {}
        self._budget_lock = asyncio.Lock()
        self._spend_cache = SpendCache(codex_sessions_dir=codex_sessions_dir)
        self._budgets_cache: list[Budget] | None = None
        self._deliveries: dict[str, asyncio.Task[Any]] = {}
        self._stopping: dict[str, int] = {}
        self._adapters: dict[str, Any] = {}
        self._native_adapters: set[str] = set()
        self._providers: dict[str, Provider] = {}
        self._event_changed = asyncio.Condition()
        self._background: set[asyncio.Task[None]] = set()
        self._closing = False
        self.idle_provider_lease = idle_provider_lease
        self.idle_timeout = idle_timeout
        self._idle_deadlines: dict[str, float] = {}
        self._idle_tasks: dict[str, asyncio.Task[None]] = {}
        self._last_liveness_probe: dict[str, float] = {}
        self._arm_checks: set[str] = set()
        self._arm_timers: dict[str, asyncio.Task[None]] = {}
        self._arm_executions: set[str] = set()

    async def initialize(self) -> list[InboxMessage]:
        ambiguous = self.store.reconcile_delivering()
        for message in ambiguous:
            worker = self.store.get_worker(message.worker_id)
            self.store.append_event(
                worker.id, "worker.reconciliation_required", message.error or {}, message.id
            )
            if worker.state is not WorkerState.RUNNING:
                self.store.update_worker(
                    worker.id,
                    state=WorkerState.INTERRUPTED,
                    active_turn_id=None,
                    last_error=message.error,
                )
        timer_candidates: set[str] = set()
        for worker in self.store.list_workers():
            if worker.state is not WorkerState.RUNNING:
                continue
            try:
                result = await self._adapter_for(worker).reconcile()
            except Exception as error:
                self.store.update_worker(
                    worker.id,
                    state=WorkerState.FAILED,
                    active_turn_id=None,
                    last_error={"code": type(error).__name__, "message": str(error)},
                )
                continue
            raw_state = str(getattr(result, "state", "gone"))
            state = {
                "running": WorkerState.RUNNING,
                "idle": WorkerState.IDLE,
                "stopped": WorkerState.STOPPED,
                "gone": WorkerState.INTERRUPTED,
                "foreign": WorkerState.FAILED,
                "blocked": WorkerState.FAILED,
            }.get(raw_state, WorkerState.FAILED)
            identity = dict(getattr(result, "provider_identity", {}) or {})
            self.store.update_worker(
                worker.id,
                state=state,
                provider_identity=identity or worker.provider_identity,
                provider_session_id=self._session_id(identity) or worker.provider_session_id,
                active_turn_id=(identity.get("active_turn_id") or identity.get("turn_id"))
                if state is WorkerState.RUNNING
                else None,
                last_error=(
                    dict(getattr(result, "detail", {}) or {})
                    if state is WorkerState.FAILED
                    else None
                ),
            )
            # A provider reporting "foreign" found a process it doesn't own
            # (e.g. a tmux session without our marker) and must never be
            # stopped by us, so its adapter can't be left cached or timed.
            if raw_state == "foreign":
                self._release_foreign_adapter(worker.id)
            elif state is not WorkerState.STOPPED:
                timer_candidates.add(worker.id)

        # Probe for live providers the previous daemon may have exited before reaping.
        # Reconciliation never launches a provider.
        for worker in self.store.list_workers():
            if worker.state in (WorkerState.RUNNING, WorkerState.STOPPED):
                continue
            if not worker.provider_identity:
                continue
            try:
                result = await self._adapter_for(worker).reconcile()
            except Exception:
                self._release_foreign_adapter(worker.id)
                continue
            raw_state = str(getattr(result, "state", "gone"))
            if raw_state == "foreign":
                self._release_foreign_adapter(worker.id)
            elif raw_state in ("running", "blocked"):
                timer_candidates.add(worker.id)
            else:
                self._release_foreign_adapter(worker.id)

        # Accepted messages are safe to retry because no provider I/O was recorded.
        workers = {worker.id: worker for worker in self.store.list_workers()}
        for message in self.store.pending_messages():
            worker = workers[message.worker_id]
            if message.state is DeliveryState.ACCEPTED or worker.state is not WorkerState.RUNNING:
                self._spawn_background(self._deliver_accepted(message.id))
        # Restart the idle clock for any worker still holding a live adapter
        # so startup doesn't grant it permanent immunity. Elapsed idle time
        # before the restart isn't carried over.
        for worker_id in timer_candidates:
            self._touch_activity(worker_id)
        await self._notify_events()
        for arm in self.store.list_arms(states=("armed",), limit=None):
            self._start_arm_timer(arm)
        for arm in self.store.list_arms(states=("due", "running"), limit=None):
            self._schedule_arm_execution(arm.id)
        for worker in self.store.list_workers():
            if (
                worker.state is WorkerState.IDLE
                and worker.config.get("stop_on_finish")
                and not self.store.pending_messages(worker.id)
                and self.store.latest_event(worker.id, kind="turn.completed") is not None
            ):
                self._spawn_background(self._auto_stop_finished_worker(worker.id))
        return ambiguous

    def _release_foreign_adapter(self, worker_id: str) -> None:
        """Drop a probe adapter that turned out to have nothing for us to own."""
        self._adapters.pop(worker_id, None)
        self._native_adapters.discard(worker_id)

    async def close(self) -> None:
        # Set before cancelling: an adapter's close() below can still emit a
        # final provider event through the sink, which would otherwise spawn
        # a fresh idle-timeout task after we've already stopped waiting for
        # the background set.
        self._closing = True
        tasks = list(self._background)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        closes = []
        for adapter in list(self._adapters.values()):
            close = getattr(adapter, "close", None)
            if close is not None:
                result = close()
                if inspect.isawaitable(result):
                    closes.append(result)
        await asyncio.gather(*closes)
        self._adapters.clear()
        self._idle_deadlines.clear()
        self._idle_tasks.clear()
        self._arm_timers.clear()
        self._last_liveness_probe.clear()

    async def spawn(
        self,
        *,
        name: str,
        provider: str | Provider,
        workspace: str,
        config: JsonObject | None = None,
        prompt: str | None = None,
        attribution_tag: str | None = None,
        dispatcher_session_id: str | None = None,
        dispatcher_session_kind: str | None = None,
        arm: JsonObject | None = None,
        max_active: int | None = None,
        wait: bool = False,
        timeout: float | None = None,
    ) -> JsonObject:
        if not isinstance(wait, bool):
            raise ValueError("wait must be a boolean")
        if timeout is not None:
            if not wait:
                raise ValueError("--timeout requires --wait")
            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not 0 < timeout < float("inf")
            ):
                raise ValueError("--timeout must be positive and finite")
        if wait and prompt is None:
            raise ValueError("--wait requires a prompt")
        path = Path(workspace).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"workspace is not a directory: {path}")
        provider_kind = Provider(provider)
        checked_config = validated_config(provider_kind, config)
        if prompt is not None:
            _require_body(prompt)
        checked_arm: tuple[list[str], str, float, str | None] | None = None
        if arm is not None:
            if not isinstance(arm, Mapping):
                raise ValueError("arm must be an object with argv, cwd, and deadline")
            checked_arm = self._validated_arm_spec(
                arm.get("argv"),
                arm.get("cwd"),
                arm.get("deadline", DEFAULT_ARM_DEADLINE_SECONDS),
                arm.get("path"),
            )
        checked_tag = validated_attribution_tag(attribution_tag)
        if max_active is not None:
            if isinstance(max_active, bool) or not isinstance(max_active, int) or max_active < 1:
                raise ValueError("--max-active must be a positive integer")
            if checked_tag is None:
                raise ValueError("--max-active requires --tag")
        async with self._budget_lock:
            self._check_budgets(name=name, attribution_tag=checked_tag, provider=provider_kind)
            if max_active is not None and checked_tag is not None:
                active = self.store.count_active_by_tag(checked_tag)
                if active >= max_active:
                    raise LimitExceeded(tag=checked_tag, active_count=active, max_active=max_active)
            worker = self.store.create_worker(
                name=name,
                provider=provider_kind,
                workspace=str(path),
                config=checked_config,
                attribution_tag=checked_tag,
                dispatcher_session_id=dispatcher_session_id,
                dispatcher_session_kind=dispatcher_session_kind,
            )
        result: JsonObject = {"worker": worker.to_dict()}
        delivery_failed = False
        timed_out_during_send = False
        wait_deadline = (
            asyncio.get_running_loop().time() + timeout if wait and timeout is not None else None
        )
        if prompt is not None:
            try:
                if wait_deadline is not None:
                    remaining = max(0.0, wait_deadline - asyncio.get_running_loop().time())
                    message = await asyncio.wait_for(
                        self.send(worker.id, prompt, MessageMode.AUTO), timeout=remaining
                    )
                else:
                    message = await self.send(worker.id, prompt, MessageMode.AUTO)
            except BudgetExceeded:
                self.store.delete_worker(worker.id)
                raise
            except TimeoutError:
                timed_out_during_send = True
                await self.stop(worker.id)
                result["worker"] = self.store.get_worker(worker.id).to_dict()
            else:
                result["message"] = message.to_dict()
                result["worker"] = self.store.get_worker(worker.id).to_dict()
                delivery_failed = message.result is DeliveryResult.FAILED
        if checked_arm is not None and not delivery_failed and not timed_out_during_send:
            arm_argv, arm_cwd, arm_deadline, arm_path = checked_arm
            result["arm"] = await self.arm(
                worker.id, arm_argv, arm_cwd, arm_deadline, path=arm_path
            )
        if wait and not delivery_failed:
            if timed_out_during_send:
                outcome = "timed_out"
                timed_out = True
            else:
                remaining_wait = (
                    max(0.0, wait_deadline - asyncio.get_running_loop().time())
                    if wait_deadline is not None
                    else None
                )
                waited = await self.wait([worker.id], timeout=remaining_wait)
                worker_wait = waited["workers"][worker.name]
                timed_out = bool(waited["timed_out"])
                outcome = str(worker_wait["outcome"])
                if timed_out:
                    await self.stop(worker.id)
                elif checked_config.get("stop_on_finish"):
                    await self._auto_stop_finished_worker(worker.id)
            final_event = self.store.latest_event(worker.id, kind="assistant.message")
            final_text = (
                final_event.payload.get("text")
                if final_event is not None and isinstance(final_event.payload.get("text"), str)
                else None
            )
            usage_rows = query_usage(
                self.store.path,
                workers=[worker.id],
                codex_sessions_dir=self._codex_sessions_dir,
            )["workers"]
            result["worker"] = self.store.get_worker(worker.id).to_dict()
            result["outcome"] = outcome
            result["timed_out"] = timed_out
            result["final_message"] = final_text
            result["usage"] = usage_rows[0] if usage_rows else None
        return result

    @staticmethod
    def _merged_fork_config(source_worker: Worker, overrides: Mapping[str, Any]) -> JsonObject:
        allowed_override_keys = {"model", "reasoning_effort", "system_prompt"}
        unknown = sorted(set(overrides) - allowed_override_keys)
        if unknown:
            raise ValueError(f"unsupported fork config overrides: {', '.join(unknown)}")
        merged = dict(source_worker.config)
        merged.pop("stop_on_finish", None)
        for key in ("model", "reasoning_effort", "system_prompt"):
            if key in overrides and overrides[key] is not None:
                if key == "system_prompt" and source_worker.provider in (
                    Provider.CLAUDE,
                    Provider.CODEX,
                ):
                    raise ValueError(
                        f"--system-prompt cannot be overridden when forking a "
                        f"{source_worker.provider} worker: the appended system prompt "
                        "is fixed by the source session"
                    )
                merged[key] = overrides[key]
        return merged

    async def fork(
        self,
        *,
        source: str,
        name: str,
        workspace: str | None = None,
        config_overrides: JsonObject | None = None,
        prompt: str | None = None,
        attribution_tag: str | None = None,
        dispatcher_session_id: str | None = None,
        dispatcher_session_kind: str | None = None,
        arm: JsonObject | None = None,
    ) -> JsonObject:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("worker name must not be empty")
        source_worker = self.store.get_worker(source)
        path = (
            Path(source_worker.workspace if workspace is None else workspace).expanduser().resolve()
        )
        if not path.is_dir():
            raise ValueError(f"workspace is not a directory: {path}")
        overrides = dict(config_overrides or {})
        system_prompt_overridden = (
            "system_prompt" in overrides and overrides["system_prompt"] is not None
        )
        # Validate overrides and merged config before taking any lock or doing I/O.
        validated_config(source_worker.provider, self._merged_fork_config(source_worker, overrides))
        if prompt is not None:
            _require_body(prompt)
        checked_tag = validated_attribution_tag(attribution_tag)
        checked_arm: tuple[list[str], str, float, str | None] | None = None
        if arm is not None:
            if not isinstance(arm, Mapping):
                raise ValueError("arm must be an object with argv, cwd, and deadline")
            checked_arm = self._validated_arm_spec(
                arm.get("argv"),
                arm.get("cwd"),
                arm.get("deadline", DEFAULT_ARM_DEADLINE_SECONDS),
                arm.get("path"),
            )

        source_lock = self._locks.setdefault(source_worker.id, asyncio.Lock())
        async with source_lock:
            source_worker = self.store.get_worker(source_worker.id)
            if (
                source_worker.state is WorkerState.RUNNING
                or source_worker.active_turn_id is not None
            ):
                raise ValueError(f"cannot fork worker {source_worker.name!r} while it is running")
            if not source_worker.provider_session_id:
                raise ValueError(
                    f"cannot fork worker {source_worker.name!r}: no provider session yet"
                )
            merged_config = self._merged_fork_config(source_worker, overrides)
            checked_config = validated_config(source_worker.provider, merged_config)
            model_changed = checked_config.get("model") != source_worker.config.get("model")
            fork_context_tokens = source_worker.context_tokens
            fork_context_window = None if model_changed else source_worker.context_window
            forked_from: JsonObject = {
                "worker_id": source_worker.id,
                "name": source_worker.name,
                "provider_session_id": source_worker.provider_session_id,
            }
            new_worker_id = str(uuid.uuid4())
            async with self._budget_lock:
                self._check_budgets(
                    name=name,
                    attribution_tag=checked_tag,
                    provider=source_worker.provider,
                )
                worker = self.store.create_worker(
                    name=name,
                    provider=source_worker.provider,
                    workspace=str(path),
                    config=checked_config,
                    worker_id=new_worker_id,
                    attribution_tag=checked_tag,
                    dispatcher_session_id=dispatcher_session_id,
                    dispatcher_session_kind=dispatcher_session_kind,
                    provider_identity={"fork_source_session_id": source_worker.provider_session_id},
                    context_tokens=fork_context_tokens,
                    context_window=fork_context_window,
                    forked_from=forked_from,
                )
            new_lock = self._locks.setdefault(worker.id, asyncio.Lock())
            fork_failed = False
            try:
                async with new_lock:
                    adapter = self._adapter_for(worker)
                    fork_fn = getattr(adapter, "fork", None)
                    if fork_fn is None:
                        raise ProviderError(
                            f"{worker.provider} adapter does not support session/fork",
                            ambiguous=False,
                        )
                    identity = await fork_fn(
                        source_worker.provider_session_id,
                        send_system_prompt=system_prompt_overridden,
                    )
                    persisted = dict(identity) if isinstance(identity, Mapping) else {}
                    session_id = self._session_id(persisted)
                    if not session_id:
                        raise ProviderError(
                            "provider adapter did not return a forked session id",
                            ambiguous=False,
                        )
                    if session_id == source_worker.provider_session_id:
                        raise ProviderError(
                            f"provider adapter returned the source session id {session_id!r} "
                            "instead of a distinct forked session",
                            ambiguous=False,
                        )
                    self.store.update_worker(
                        worker.id,
                        provider_session_id=session_id,
                        provider_identity=persisted or worker.provider_identity,
                    )
                    self._touch_activity(worker.id)
            except BaseException:
                fork_failed = True
                if (adapter := self._adapters.pop(worker.id, None)) is not None:
                    with contextlib.suppress(Exception):
                        await adapter.stop()
                self._native_adapters.discard(worker.id)
                self._cancel_idle_timer(worker.id)
                self._providers.pop(worker.id, None)
                self.store.delete_worker(worker.id)
                raise
            finally:
                if fork_failed:
                    self._locks.pop(worker.id, None)

        result: JsonObject = {
            "worker": self.store.get_worker(worker.id).to_dict(),
            "forked_from": forked_from,
        }
        delivery_failed = False
        if prompt is not None:
            try:
                message = await self.send(worker.id, prompt, MessageMode.AUTO)
            except BudgetExceeded:
                async with new_lock:
                    if not self.store.messages(worker.id):
                        if (adapter := self._adapters.pop(worker.id, None)) is not None:
                            with contextlib.suppress(Exception):
                                await adapter.stop()
                        self._native_adapters.discard(worker.id)
                        self._cancel_idle_timer(worker.id)
                        self._providers.pop(worker.id, None)
                        self.store.delete_worker(worker.id)
                        self._locks.pop(worker.id, None)
                raise
            result["message"] = message.to_dict()
            result["worker"] = self.store.get_worker(worker.id).to_dict()
            delivery_failed = message.result is DeliveryResult.FAILED
        else:
            self._schedule_adapter_reap(worker.id)
        if checked_arm is not None and not delivery_failed:
            arm_argv, arm_cwd, arm_deadline, arm_path = checked_arm
            result["arm"] = await self.arm(
                worker.id, arm_argv, arm_cwd, arm_deadline, path=arm_path
            )
        return result

    async def set_model(
        self,
        reference: str,
        *,
        model: str,
        reasoning_effort: str | None = None,
    ) -> JsonObject:
        if not isinstance(model, str) or not model.strip() or "\0" in model:
            raise ValueError("model must be a non-empty string without NUL bytes")
        worker = self.store.get_worker(reference)
        lock = self._locks.setdefault(worker.id, asyncio.Lock())
        async with lock:
            worker = self.store.get_worker(worker.id)
            if worker.state is WorkerState.RUNNING or worker.active_turn_id is not None:
                raise ValueError(
                    f"cannot change model for worker {worker.name!r} while it is running"
                )
            previous: JsonObject = {
                "model": worker.config.get("model"),
                "reasoning_effort": worker.config.get("reasoning_effort"),
            }
            candidate_config = dict(worker.config)
            candidate_config["model"] = model
            if reasoning_effort is not None:
                candidate_config["reasoning_effort"] = reasoning_effort
            checked_config = validated_config(worker.provider, candidate_config)
            if not worker.provider_session_id:
                updated = self.store.update_worker(
                    worker.id,
                    config=checked_config,
                    context_window=None,
                )
                self.store.append_event(
                    worker.id,
                    "worker.model_updated",
                    {
                        "previous": previous,
                        "model": checked_config.get("model"),
                        "reasoning_effort": checked_config.get("reasoning_effort"),
                        "applied": False,
                    },
                )
                await self._notify_events()
                return {
                    "worker": updated.to_dict(),
                    "previous": previous,
                    "applied": False,
                }

            if (existing := self._adapters.pop(worker.id, None)) is not None:
                self._native_adapters.discard(worker.id)
                self._cancel_idle_timer(worker.id)
                with contextlib.suppress(Exception):
                    await existing.stop()

            candidate_worker = replace(worker, config=checked_config)
            candidate_adapter, _ = self._build_adapter(candidate_worker)
            open_fn = getattr(candidate_adapter, "open_session", None)
            if open_fn is None:
                raise ProviderError(
                    f"{worker.provider} adapter does not support live set-model",
                    ambiguous=False,
                )
            try:
                identity = await open_fn()
            finally:
                with contextlib.suppress(Exception):
                    await candidate_adapter.stop()
                self._cancel_idle_timer(worker.id)

            persisted = dict(identity) if isinstance(identity, Mapping) else {}
            if persisted:
                persisted["pid"] = None
                persisted["process_start"] = None
            updated = self.store.update_worker(
                worker.id,
                config=checked_config,
                provider_identity=persisted or worker.provider_identity,
                provider_session_id=self._session_id(persisted) or worker.provider_session_id,
                context_window=None,
            )
            self.store.append_event(
                worker.id,
                "worker.model_updated",
                {
                    "previous": previous,
                    "model": checked_config.get("model"),
                    "reasoning_effort": checked_config.get("reasoning_effort"),
                    "applied": True,
                },
            )
            await self._notify_events()
            return {
                "worker": updated.to_dict(),
                "previous": previous,
                "applied": True,
            }

    async def send(
        self, reference: str, body: str, mode: str | MessageMode = MessageMode.AUTO
    ) -> InboxMessage:
        _require_body(body)
        parsed_mode = MessageMode(mode)
        worker = self.store.get_worker(reference)
        async with self._budget_lock:
            worker = self.store.get_worker(worker.id)
            adapter = self._adapters.get(worker.id)
            capabilities = getattr(adapter, "capabilities", None)
            supports_steer = capabilities is None or bool(getattr(capabilities, "live_steer", True))
            starts_new_turn = (
                parsed_mode in (MessageMode.INTERRUPT, MessageMode.NEXT)
                or (
                    worker.state is not WorkerState.RUNNING and parsed_mode is not MessageMode.STEER
                )
                or (
                    parsed_mode is MessageMode.AUTO
                    and worker.state is WorkerState.RUNNING
                    and not supports_steer
                )
            )
            if starts_new_turn:
                self._check_budgets(
                    name=worker.name,
                    attribution_tag=worker.attribution_tag,
                    provider=worker.provider,
                )
        message = self.store.accept_message(worker.id, parsed_mode, body)
        return await self._deliver_accepted(message.id)

    async def _deliver_accepted(self, message_id: str) -> InboxMessage:
        message = self.store.get_message(message_id)
        lock = self._locks.setdefault(message.worker_id, asyncio.Lock())
        async with lock:
            message = self.store.get_message(message_id)
            if message.state not in {DeliveryState.ACCEPTED, DeliveryState.QUEUED}:
                return message
            if message.worker_id in self._stopping:
                return self._fail_without_io(message, "worker_stopping", "worker is stopping")
            worker = self.store.get_worker(message.worker_id)
            if message.mode is MessageMode.NEXT and worker.state is WorkerState.RUNNING:
                return self.store.finish_message(
                    message.id,
                    state=DeliveryState.QUEUED,
                    result=DeliveryResult.QUEUED,
                    provider_ack={"reason": "active turn"},
                )
            if message.mode is MessageMode.STEER and worker.state is not WorkerState.RUNNING:
                return self._fail_without_io(
                    message, "no_active_turn", "steer requires an active turn"
                )

            adapter = self._adapter_for(worker)
            capabilities = getattr(adapter, "capabilities", None)
            supports_steer = capabilities is None or bool(getattr(capabilities, "live_steer", True))
            if not supports_steer:
                # This provider takes one message per turn. A follow-up waits
                # here, and the turn's terminal event delivers it.
                if message.mode is MessageMode.STEER:
                    return self._fail_without_io(
                        message, "steer_unsupported", f"{worker.provider} workers cannot steer"
                    )
                if message.mode is MessageMode.AUTO and worker.state is WorkerState.RUNNING:
                    return self.store.finish_message(
                        message.id,
                        state=DeliveryState.QUEUED,
                        result=DeliveryResult.QUEUED,
                        provider_ack={"reason": "active turn"},
                    )
            if worker.state is not WorkerState.RUNNING or message.mode is MessageMode.INTERRUPT:
                try:
                    self._check_budgets(
                        name=worker.name,
                        attribution_tag=worker.attribution_tag,
                        provider=worker.provider,
                    )
                except BudgetExceeded as error:
                    return self._fail_budget_and_drain(worker.id, message, error)
            message = self.store.mark_delivering(message.id)
            self._touch_activity(worker.id)
            prior_events = self.store.events(worker.id)
            prior_cursor = prior_events[-1].id if prior_events else 0

            async def run_delivery() -> tuple[Any, DeliveryResult | None]:
                if message.mode is MessageMode.INTERRUPT:
                    if worker.state is WorkerState.RUNNING:
                        interrupt_ack = await adapter.interrupt()
                        if not self._ack_accepted(interrupt_ack):
                            return interrupt_ack, None
                        # Re-check after interrupt settles, as cancellation may record final usage.
                        self._check_budgets(
                            name=worker.name,
                            attribution_tag=worker.attribution_tag,
                            provider=worker.provider,
                        )
                    return (
                        await self._start_adapter(worker, adapter, message),
                        DeliveryResult.INTERRUPTED_REPLACEMENT,
                    )
                if message.mode is MessageMode.STEER:
                    return await self._steer_adapter(worker, adapter, message), None
                if message.mode is MessageMode.AUTO and worker.state is WorkerState.RUNNING:
                    steer_ack = await self._steer_adapter(worker, adapter, message)
                    if supports_steer and not self._ack_accepted(steer_ack):
                        self.store.append_event(
                            worker.id,
                            "delivery.steer_rejected",
                            self._ack_detail(steer_ack),
                            message.id,
                        )
                        return await self._start_adapter(worker, adapter, message), None
                    return steer_ack, None
                return await self._start_adapter(worker, adapter, message), None

            delivery_task = asyncio.create_task(run_delivery())
            self._deliveries[worker.id] = delivery_task
            try:
                ack, result_override = await delivery_task
            except BudgetExceeded as error:
                self._persist_adapter_identity(worker.id, adapter)
                return self._fail_budget_and_drain(worker.id, message, error)
            except ProviderError as error:
                self._persist_adapter_identity(worker.id, adapter)
                if (
                    not error.ambiguous
                    and worker.state is WorkerState.RUNNING
                    and message.mode is not MessageMode.INTERRUPT
                ):
                    if message.mode is MessageMode.STEER:
                        return self._fail_without_io(message, "steer_refused", str(error))
                    queued = self.store.finish_message(
                        message.id,
                        state=DeliveryState.QUEUED,
                        result=DeliveryResult.QUEUED,
                        provider_ack={"reason": str(error)},
                    )
                    # A turn that completed during delivery could have missed this message.
                    if self.store.get_worker(worker.id).state is WorkerState.IDLE and (
                        pending := self.store.pending_messages(worker.id)
                    ):
                        self._spawn_background(self._deliver_accepted(pending[0].id))
                    await self._notify_events()
                    return queued
                return self._finish_exception(message, error, ambiguous=error.ambiguous)
            except asyncio.CancelledError:
                self._persist_adapter_identity(worker.id, adapter)
                current = asyncio.current_task()
                if worker.id in self._stopping and (current is None or current.cancelling() == 0):
                    return self._fail_without_io(
                        message, "stopped_during_delivery", "worker stopped during delivery"
                    )
                self._finish_exception(
                    message,
                    RuntimeError("delivery cancelled before provider acknowledgment"),
                    ambiguous=True,
                )
                raise
            except Exception as error:
                self._persist_adapter_identity(worker.id, adapter)
                return self._finish_exception(message, error, ambiguous=True)
            finally:
                if self._deliveries.get(worker.id) is delivery_task:
                    self._deliveries.pop(worker.id, None)

            if not self._ack_accepted(ack):
                return self._finish_rejected(message, ack)
            normalized = self._normalize_ack(ack, result_override=result_override)
            self.store.finish_message(
                message.id,
                state=DeliveryState.DELIVERED,
                result=normalized.result,
                provider_ack=normalized.provider_ack,
            )
            terminal_during_delivery = next(
                (
                    event
                    for event in reversed(self.store.events(worker.id, after=prior_cursor))
                    if event.kind in TERMINAL_EVENT_KINDS
                ),
                None,
            )
            terminal_matches_ack = self._terminal_matches_ack(terminal_during_delivery, normalized)
            changes: JsonObject = {
                "provider_session_id": normalized.provider_session_id or worker.provider_session_id,
                "provider_identity": normalized.provider_identity or worker.provider_identity,
            }
            if not terminal_matches_ack:
                changes |= {
                    "state": WorkerState.RUNNING,
                    "active_turn_id": normalized.active_turn_id,
                    "last_error": None,
                }
            self.store.update_worker(worker.id, **changes)
            if not terminal_matches_ack:
                self.store.append_event(
                    worker.id,
                    "worker.running",
                    {"delivery": normalized.result, "active_turn_id": normalized.active_turn_id},
                    message.id,
                )
            await self._notify_events()
            return self.store.get_message(message.id)

    def _fail_without_io(self, message: InboxMessage, code: str, detail: str) -> InboxMessage:
        finished = self.store.finish_message(
            message.id,
            state=DeliveryState.FAILED,
            result=DeliveryResult.FAILED,
            error={"code": code, "message": detail},
        )
        self._spawn_background(self._notify_events())
        return finished

    def _fail_budget_and_drain(
        self, worker_id: str, message: InboxMessage, error: BudgetExceeded
    ) -> InboxMessage:
        finished = self._fail_without_io(message, error.code, str(error))
        worker = self.store.get_worker(worker_id)
        if worker.state in (WorkerState.IDLE, WorkerState.INTERRUPTED):
            for pending in self.store.pending_messages(worker_id):
                self._fail_without_io(pending, error.code, str(error))
            if (
                worker.state is WorkerState.IDLE
                and worker.config.get("stop_on_finish")
                and self.store.latest_event(worker_id, kind="turn.completed") is not None
            ):
                self._spawn_background(self._auto_stop_finished_worker(worker_id))
        return finished

    def _finish_exception(
        self, message: InboxMessage, error: BaseException, *, ambiguous: bool
    ) -> InboxMessage:
        detail: JsonObject = {
            "code": type(error).__name__,
            "message": str(error),
        }
        if isinstance(error, ProviderError):
            detail.update(error.detail)
        state = DeliveryState.AMBIGUOUS if ambiguous else DeliveryState.FAILED
        result = DeliveryResult.AMBIGUOUS if ambiguous else DeliveryResult.FAILED
        self.store.update_worker(
            message.worker_id,
            state=WorkerState.INTERRUPTED if ambiguous else WorkerState.FAILED,
            active_turn_id=None,
            last_error=detail,
        )
        finished = self.store.finish_message(message.id, state=state, result=result, error=detail)
        if not ambiguous:
            self._schedule_adapter_reap(message.worker_id)
        self._spawn_background(self._notify_events())
        return finished

    def _finish_rejected(self, message: InboxMessage, ack: Any) -> InboxMessage:
        detail = self._ack_detail(ack)
        error = detail.get("error") if isinstance(detail.get("error"), dict) else detail
        worker_id = message.worker_id
        if (adapter := self._adapters.get(worker_id)) is not None:
            self._persist_adapter_identity(worker_id, adapter)
        self.store.update_worker(worker_id, state=WorkerState.FAILED, last_error=error)
        finished = self.store.finish_message(
            message.id,
            state=DeliveryState.FAILED,
            result=DeliveryResult.FAILED,
            provider_ack=detail,
            error=error,
        )
        self._schedule_adapter_reap(worker_id)
        self._spawn_background(self._notify_events())
        return finished

    async def recv(
        self,
        reference: str,
        *,
        after: int = 0,
        follow: bool = False,
        timeout: float | None = None,
        limit: int = 1000,
    ) -> JsonObject:
        worker = self.store.get_worker(reference)
        events = self.store.events(worker.id, after=after, limit=limit)
        if follow and not events:
            deadline = None if timeout is None else asyncio.get_running_loop().time() + timeout
            while not events:
                remaining = (
                    None if deadline is None else deadline - asyncio.get_running_loop().time()
                )
                if remaining is not None and remaining <= 0:
                    break
                try:
                    async with self._event_changed:
                        await asyncio.wait_for(self._event_changed.wait(), timeout=remaining)
                except TimeoutError:
                    break
                events = self.store.events(worker.id, after=after, limit=limit)
        event_dicts, last_event_id = self._event_page(events)
        cursor = last_event_id if last_event_id is not None else after
        latest = self.store.latest_event(worker.id)
        return {
            "worker_id": worker.id,
            "events": event_dicts,
            "cursor": cursor,
            "has_more": latest is not None and latest.id > cursor,
            "timed_out": bool(follow and not events),
        }

    @staticmethod
    def _event_page(events: list[Event]) -> tuple[list[JsonObject], int | None]:
        page: list[JsonObject] = []
        size = 0
        last_event_id = None
        for event in events:
            event_dict = event.to_dict()
            event_size = len(encode_frame(event_dict)) - 1
            if page and size + event_size > MAX_RESULT_BYTES:
                break
            page.append(event_dict)
            size += event_size
            last_event_id = event.id
        return page, last_event_id

    async def status(
        self,
        reference: str | None = None,
        *,
        state: WorkerState | None = None,
        include_all: bool = False,
        limit: int | None = None,
        tag: str | None = None,
        prefix: str | None = None,
    ) -> JsonObject:
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            raise ValueError("--limit must be positive")
        checked_tag = validated_selector(SelectorKind.TAG, tag)[1] if tag is not None else None
        checked_prefix = (
            validated_selector(SelectorKind.PREFIX, prefix)[1] if prefix is not None else None
        )
        if reference is None:
            effective_limit = (
                limit if limit is not None else (100 if include_all and state is None else None)
            )
            rows, omitted = self.store.worker_status_listing(
                state=WorkerState(state) if state is not None else None,
                active_only=state is None and not include_all,
                limit=effective_limit,
                tag=checked_tag,
                prefix=checked_prefix,
            )
            for row in rows:
                if row["state"] in omitted:
                    omitted[row["state"]] -= 1
            return {
                "workers": rows,
                "omitted_terminal": {k: v for k, v in omitted.items() if v > 0},
            }
        if (
            state is not None
            or include_all
            or limit is not None
            or checked_tag is not None
            or checked_prefix is not None
        ):
            raise ValueError(
                "--state, --all, --limit, --tag and --prefix are only valid when listing workers"
            )

        worker = self.store.get_worker(reference)
        latest = self.store.latest_event(worker.id)
        worker_record = worker.to_dict()
        return {
            "worker": worker_record,
            "arm": (arm.to_dict() if (arm := self.store.worker_arm(worker.id)) else None),
            "workers": [
                {
                    "worker": worker_record,
                    "attribution": attribution_record(worker),
                    "messages": [message.to_dict() for message in self.store.messages(worker.id)],
                    "usage": self.store.usage_totals(worker.id),
                    "cursor": latest.id if latest is not None else 0,
                }
            ],
        }

    async def history(self, reference: str, *, after: int = 0, limit: int = 200) -> JsonObject:
        """Everything durable about one worker, stopped or running.

        The provider session identity travels with the tag so a collector
        reading the provider's own logs can attribute a native session without
        Daemond having to observe it twice.
        """

        worker = self.store.get_worker(reference)
        events, last_event_id = self._event_page(
            self.store.events(worker.id, after=after, limit=limit)
        )
        latest = self.store.latest_event(worker.id)
        cursor = last_event_id if last_event_id is not None else after
        return {
            "worker": worker.to_dict(),
            "attribution": attribution_record(worker),
            "messages": [message.to_dict() for message in self.store.messages(worker.id)],
            "events": events,
            "usage": self.store.usage_totals(worker.id),
            "usage_reports": [report.to_dict() for report in self.store.usage_reports(worker.id)],
            "cursor": cursor,
            "has_more": latest is not None and latest.id > cursor,
            "latest_cursor": latest.id if latest is not None else 0,
        }

    async def wait(
        self,
        references: list[str],
        *,
        wait_any: bool = False,
        timeout: float | None = None,
        after: int | None = None,
    ) -> JsonObject:
        if not references:
            raise ValueError("at least one worker is required")
        workers = [self.store.get_worker(reference) for reference in references]
        boundaries = {
            worker.id: after if after is not None else self._default_wait_boundary(worker.id)
            for worker in workers
        }
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        while True:
            running_worker_ids: list[str] = []
            now = loop.time()
            for worker in workers:
                if self.store.get_worker(worker.id).state is WorkerState.RUNNING:
                    running_worker_ids.append(worker.id)
                    last_probe = self._last_liveness_probe.get(worker.id)
                    if last_probe is None or now - last_probe >= LIVENESS_POLL_SECONDS:
                        self._last_liveness_probe[worker.id] = now
                        await self._probe_provider_liveness(worker.id)
            results = {
                worker.name: self._wait_result(worker, boundaries[worker.id]) for worker in workers
            }
            resolved = [result for result in results.values() if result["outcome"] != "pending"]
            if (wait_any and resolved) or (not wait_any and len(resolved) == len(workers)):
                return {
                    "mode": "any" if wait_any else "all",
                    "workers": results,
                    "timed_out": False,
                }
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                for result in results.values():
                    if result["outcome"] == "pending":
                        result["outcome"] = "timed_out"
                return {"mode": "any" if wait_any else "all", "workers": results, "timed_out": True}
            try:
                async with self._event_changed:
                    poll_timeout = min(
                        (
                            max(
                                0.0,
                                self._last_liveness_probe[worker_id]
                                + LIVENESS_POLL_SECONDS
                                - loop.time(),
                            )
                            for worker_id in running_worker_ids
                        ),
                        default=LIVENESS_POLL_SECONDS,
                    )
                    if remaining is not None:
                        poll_timeout = min(remaining, poll_timeout)
                    await asyncio.wait_for(self._event_changed.wait(), timeout=poll_timeout)
            except TimeoutError:
                continue

    async def _probe_provider_liveness(self, worker_id: str) -> None:
        # A delivery in flight holds this lock while the adapter may be mid-launch,
        # when a liveness answer is meaningless. The probe must never block wait.
        lock = self._locks.get(worker_id)
        if lock is not None and lock.locked():
            return
        worker = self.store.get_worker(worker_id)
        if worker.state is not WorkerState.RUNNING:
            return
        created_for_probe = worker_id not in self._adapters
        adapter = self._adapter_for(worker)
        try:
            alive = await self._adapter_is_alive(adapter)
        finally:
            if created_for_probe:
                self._release_foreign_adapter(worker_id)
        if alive:
            return
        worker = self.store.get_worker(worker_id)
        if worker.state is not WorkerState.RUNNING:
            return
        await self._record_provider_exit(worker, adapter)

    async def _adapter_is_alive(self, adapter: Any) -> bool:
        try:
            return bool(await adapter.alive())
        except Exception:
            # A failed probe cannot establish that the provider exited.
            return True

    async def _record_provider_exit(self, worker: Worker, adapter: Any) -> None:
        identity = getattr(adapter, "identity", None)
        pid = identity.get("pid") if isinstance(identity, Mapping) else None
        if pid is None:
            pid = worker.provider_identity.get("pid")
        turn_id = worker.active_turn_id
        process = f"provider process {pid}" if pid is not None else "provider process"
        await self._record_provider_event(
            worker.id,
            "provider.exited",
            {
                **({"pid": pid} if pid is not None else {}),
                "active_turn_id": turn_id,
                "message": f"{process} exited during turn {turn_id}",
            },
            None,
        )

    def _wait_result(self, worker: Worker, after: int) -> JsonObject:
        events = self.store.events_by_kind(worker.id, TERMINAL_EVENT_KINDS, after=after)
        current_worker = self.store.get_worker(worker.id)
        terminal = next(
            (
                event
                for event in reversed(events)
                if event.kind in TERMINAL_EVENT_KINDS
                and (
                    current_worker.active_turn_id is None
                    or self._event_turn_id(event) == current_worker.active_turn_id
                )
            ),
            None,
        )
        outcome = (
            TERMINAL_EVENT_KINDS[terminal.kind]
            if terminal
            else {
                WorkerState.FAILED: "failed",
                WorkerState.STOPPED: "stopped",
                WorkerState.INTERRUPTED: "interrupted",
            }.get(current_worker.state, "pending")
        )
        latest = self.store.latest_event(worker.id)
        result = {
            "worker_id": worker.id,
            "state": current_worker.state,
            "outcome": outcome,
            "event": terminal.to_dict() if terminal else None,
            "cursor": latest.id if latest is not None and latest.id > after else after,
        }
        if outcome == "failed":
            payload = terminal.payload if terminal else current_worker.last_error
            message = provider_failure_message(payload) if payload is not None else None
            if message is not None:
                result["message"] = message
        return result

    def _default_wait_boundary(self, worker_id: str) -> int:
        running = self.store.latest_event(worker_id, kind="worker.running")
        return running.id if running is not None else 0

    async def stop(self, reference: str) -> Worker:
        worker = self.store.get_worker(reference)
        lock = self._locks.setdefault(worker.id, asyncio.Lock())
        self._stopping[worker.id] = self._stopping.get(worker.id, 0) + 1
        try:
            if (delivery := self._deliveries.get(worker.id)) is not None and not delivery.done():
                delivery.cancel()
            async with lock:
                return await self._stop_locked(worker)
        finally:
            remaining = self._stopping.get(worker.id, 1) - 1
            if remaining <= 0:
                self._stopping.pop(worker.id, None)
            else:
                self._stopping[worker.id] = remaining

    async def _stop_locked(self, worker: Worker) -> Worker:
        """Stop a worker's provider process. Caller must hold its lock."""
        adapter = self._adapter_for(worker)
        await self._stop_with_adapter(worker, adapter, reason="explicit_stop")
        return self.store.get_worker(worker.id)

    async def _stop_with_adapter(self, worker: Worker, adapter: Any, *, reason: str) -> None:
        """Tear down a worker's live adapter. Caller must hold its lock."""
        failure_payload: JsonObject | None = None
        try:
            if worker.active_turn_id is not None:
                payload: JsonObject = {"reason": reason, "active_turn_id": worker.active_turn_id}
                if reason == "idle_timeout":
                    payload["idle_timeout_seconds"] = self.idle_timeout
                event = await self._record_provider_event(
                    worker.id,
                    "turn.failed" if reason == "idle_timeout" else "turn.interrupted",
                    payload,
                    None,
                )
                if reason == "idle_timeout":
                    failure_payload = event.payload
        finally:
            # Storage failure must not prevent terminating the provider process.
            await adapter.stop()
        last_error = (
            failure_payload
            if failure_payload is not None
            else self.store.get_worker(worker.id).last_error
        )
        self.store.update_worker(
            worker.id,
            state=WorkerState.STOPPED,
            active_turn_id=None,
            process=None,
            last_error=last_error,
        )
        stopped_payload: JsonObject = {"resumable": True}
        if reason != "explicit_stop":
            stopped_payload["reason"] = reason
        self.store.append_event(worker.id, "worker.stopped", stopped_payload)
        await self._notify_events()
        self._adapters.pop(worker.id, None)
        self._native_adapters.discard(worker.id)
        self._cancel_idle_timer(worker.id)

    async def _auto_stop_finished_worker(self, worker_id: str) -> None:
        lock = self._locks.setdefault(worker_id, asyncio.Lock())
        async with lock:
            worker = self.store.get_worker(worker_id)
            if worker.state is not WorkerState.IDLE or self.store.pending_messages(worker_id):
                return
            if (adapter := self._adapters.get(worker_id)) is not None:
                await self._stop_with_adapter(worker, adapter, reason="stop_on_finish")
            else:
                self.store.update_worker(
                    worker.id,
                    state=WorkerState.STOPPED,
                    active_turn_id=None,
                    process=None,
                )
                self.store.append_event(
                    worker.id,
                    "worker.stopped",
                    {"resumable": True, "reason": "stop_on_finish"},
                )
                self._cancel_idle_timer(worker.id)
            if (arm := self.store.worker_arm(worker_id)) is not None and arm.state == "armed":
                self._settle_arm(arm, "completed")
            await self._notify_events()

    def _adapter_config(self, worker: Worker) -> JsonObject:
        config = dict(worker.config)
        if worker.attribution_tag is not None:
            config["attribution_tag"] = worker.attribution_tag
        return config

    def _build_adapter(self, worker: Worker) -> tuple[Any, bool]:
        create = getattr(self.adapter_factory, "create", None)
        if callable(create):
            return create(worker, self._core_event_sink(worker.id)), False
        factory = self.adapter_factory
        adapter_config = self._adapter_config(worker)
        persisted = self._persisted_identity(worker)
        if factory is None:
            from .providers.acp import AcpAdapter

            adapter: Any = AcpAdapter(
                worker_id=worker.id,
                workspace=Path(worker.workspace),
                persisted_identity=persisted,
                config=adapter_config,
                event_sink=self._provider_event_sink(worker.id),
                provider=worker.provider,
            )
        elif callable(factory):
            adapter = factory(
                worker_id=worker.id,
                workspace=Path(worker.workspace),
                persisted_identity=persisted,
                config=adapter_config,
                event_sink=self._provider_event_sink(worker.id),
            )
        else:
            raise TypeError(f"unsupported adapter factory: {factory!r}")
        return adapter, True

    def _adapter_for(self, worker: Worker) -> Any:
        adapter = self._adapters.get(worker.id)
        if adapter is not None:
            return adapter
        adapter, is_native = self._build_adapter(worker)
        if is_native:
            self._native_adapters.add(worker.id)
        self._adapters[worker.id] = adapter
        return adapter

    def _core_event_sink(self, worker_id: str) -> Callable[[str, JsonObject, str | None], Any]:
        async def sink(kind: str, payload: JsonObject, message_id: str | None = None) -> Event:
            return await self._record_provider_event(worker_id, kind, payload, message_id)

        return sink

    def _provider_event_sink(self, worker_id: str) -> Callable[[Any], Any]:
        async def sink(provider_event: Any) -> None:
            kind = str(
                getattr(provider_event, "kind", getattr(provider_event, "type", "provider.event"))
            )
            payload = getattr(provider_event, "payload", None)
            if payload is None:
                payload = getattr(provider_event, "detail", {})
            message_id = getattr(provider_event, "message_id", None)
            normalized_payload = dict(payload)
            if provider_name := getattr(provider_event, "provider_event", None):
                normalized_payload.setdefault("provider_event", provider_name)
            await self._record_provider_event(worker_id, kind, normalized_payload, message_id)

        return sink

    async def _record_provider_event(
        self, worker_id: str, kind: str, payload: JsonObject, message_id: str | None
    ) -> Event:
        # Any event kind counts as activity: both adapters only forward
        # events for real observations (Claude's hook watcher emits once per
        # new hook record, Codex forwards its JSONL stream), not synthetic
        # heartbeats. A future provider that adds one should be excluded by
        # kind here rather than by building an activity-classification layer.
        self._touch_activity(worker_id)
        event = self.store.append_event(worker_id, kind, payload, message_id)
        self._record_usage(worker_id, event, event.payload, message_id)
        self._record_context_usage(worker_id, event.payload)
        if kind in TERMINAL_EVENT_KINDS:
            state = {
                "turn.completed": WorkerState.IDLE,
                "turn.failed": WorkerState.FAILED,
                "turn.interrupted": WorkerState.INTERRUPTED,
                "provider.failure": WorkerState.FAILED,
                "provider.connection.failed": WorkerState.FAILED,
                "provider.exited": WorkerState.FAILED,
            }[kind]
            worker = self.store.get_worker(worker_id)
            event_turn_id = self._event_turn_id(event)
            stale = bool(
                worker.active_turn_id and event_turn_id and event_turn_id != worker.active_turn_id
            )
            if not stale:
                last_error = None
                if state is WorkerState.FAILED:
                    last_error = dict(event.payload)
                    if message := provider_failure_message(event.payload):
                        last_error["message"] = message
                self.store.update_worker(
                    worker_id,
                    state=state,
                    active_turn_id=None,
                    last_error=last_error,
                )
                if state is WorkerState.IDLE and (queued := self.store.pending_messages(worker_id)):
                    self._spawn_background(self._deliver_accepted(queued[0].id))
                elif state is WorkerState.IDLE and worker.config.get("stop_on_finish"):
                    self._spawn_background(self._auto_stop_finished_worker(worker_id))
                elif state in (WorkerState.IDLE, WorkerState.FAILED):
                    self._schedule_adapter_reap(worker_id)
        await self._notify_events()
        return event

    def _record_usage(
        self, worker_id: str, event: Event, payload: JsonObject, message_id: str | None
    ) -> None:
        """Persist the tokens an event reported, if it reported any.

        An event that carries no usage is not backfilled with a zero: the
        worker's totals report how many turns went unobserved instead.
        """

        provider = self._provider_of(worker_id)
        observation = usage_observation(provider, event.kind, payload)
        if observation is None:
            return
        self.store.record_usage(
            worker_id, provider, observation, event_id=event.id, message_id=message_id
        )
        self._spend_cache.invalidate(worker_id)

    def _record_context_usage(self, worker_id: str, payload: JsonObject) -> None:
        if payload.get("provider_event") != "acp/usage_update":
            return
        changes: JsonObject = {}
        used = payload.get("used")
        if isinstance(used, int) and not isinstance(used, bool) and used >= 0:
            changes["context_tokens"] = used
        size = payload.get("size")
        if isinstance(size, int) and not isinstance(size, bool) and size > 0:
            changes["context_window"] = size
        if changes:
            self.store.update_worker(worker_id, **changes)

    def _provider_of(self, worker_id: str) -> Provider:
        provider = self._providers.get(worker_id)
        if provider is None:
            provider = self.store.get_worker(worker_id).provider
            self._providers[worker_id] = provider
        return provider

    async def _notify_events(self) -> None:
        async with self._event_changed:
            self._event_changed.notify_all()
        for worker_id in self.store.armed_worker_ids():
            self._schedule_arm_check(worker_id)

    @staticmethod
    def _validated_arm_spec(
        argv: Any, cwd: Any, deadline: Any, path: Any = None
    ) -> tuple[list[str], str, float, str | None]:
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(item, str) for item in argv)
            or not argv[0]
            or not os.path.isabs(argv[0])
        ):
            raise ValueError("arm command must begin with an absolute executable path")
        if not isinstance(cwd, str) or not os.path.isdir(cwd):
            raise ValueError(f"arm cwd is not a directory: {cwd}")
        if (
            isinstance(deadline, bool)
            or not isinstance(deadline, (int, float))
            or not 0 < deadline < float("inf")
        ):
            raise ValueError("arm deadline must be positive and finite")
        if path is not None and (not isinstance(path, str) or "\0" in path):
            raise ValueError("arm path must be a string without NUL bytes")
        return list(argv), cwd, float(deadline), (path or None)

    async def arm(
        self,
        reference: str,
        argv: list[str],
        cwd: str,
        deadline: float,
        path: str | None = None,
    ) -> JsonObject:
        checked_argv, checked_cwd, checked_deadline, checked_path = self._validated_arm_spec(
            argv, cwd, deadline, path
        )
        worker = self.store.get_worker(reference)
        deadline_at = (datetime.now(UTC) + timedelta(seconds=checked_deadline)).isoformat()
        arm = self.store.create_arm(
            worker.id, checked_argv, checked_cwd, deadline_at, path=checked_path
        )
        self._start_arm_timer(arm)
        self._schedule_arm_check(worker.id)
        return arm.to_dict()

    async def arms(
        self, *, include_all: bool = False, limit: int | None = None
    ) -> list[JsonObject]:
        if limit is not None and (isinstance(limit, bool) or limit < 1):
            raise ValueError("arm list limit must be positive")
        states: tuple[str, ...] | None = None if include_all else ("armed",)
        effective_limit = (
            limit if limit is not None else (DEFAULT_ARM_HISTORY_LIMIT if include_all else None)
        )
        return [arm.to_dict() for arm in self.store.list_arms(states=states, limit=effective_limit)]

    async def disarm(self, reference: str) -> JsonObject:
        worker = self.store.get_worker(reference)
        arm = self.store.worker_arm(worker.id)
        if arm is None:
            raise ValueError(f"worker has no arm: {reference}")
        result = self.store.cancel_arm(arm.id)
        if arm.state == "armed" and result.state == "cancelled":
            self._cancel_arm_timer(result.id)
        return result.to_dict()

    def _schedule_arm_check(self, worker_id: str) -> None:
        if self._closing:
            return
        if worker_id in self._arm_checks:
            return
        self._arm_checks.add(worker_id)
        self._spawn_background(self._check_arm(worker_id))

    async def _check_arm(self, worker_id: str) -> None:
        try:
            # Delivery holds this lock, and pending_messages cannot see a message it
            # has claimed. Reading store state fresh under the lock also covers any
            # notification that arrived while this check waited.
            async with self._locks.setdefault(worker_id, asyncio.Lock()):
                arm = self.store.worker_arm(worker_id)
                if arm is None or arm.state != "armed":
                    return
                if datetime.now(UTC) >= datetime.fromisoformat(arm.deadline_at):
                    outcome = "deadline"
                else:
                    worker = self.store.get_worker(worker_id)
                    if worker.state is WorkerState.RUNNING:
                        return
                    if worker.state is WorkerState.IDLE:
                        if self.store.pending_delivery_count(worker_id):
                            return
                        if (
                            worker.config.get("stop_on_finish")
                            and self.store.latest_event(worker_id, kind="turn.completed")
                            is not None
                        ):
                            return
                        outcome = "completed"
                    elif worker.state is WorkerState.STOPPED:
                        stopped_event = self.store.latest_event(worker_id, kind="worker.stopped")
                        if (
                            worker.config.get("stop_on_finish")
                            and stopped_event is not None
                            and stopped_event.payload.get("reason") == "stop_on_finish"
                        ):
                            outcome = "completed"
                        else:
                            outcome = "stopped"
                    else:
                        outcome = {
                            WorkerState.FAILED: "failed",
                            WorkerState.INTERRUPTED: "interrupted",
                        }[worker.state]
                self._settle_arm(arm, outcome)
        finally:
            self._arm_checks.discard(worker_id)

    def _settle_arm(self, arm: Arm, outcome: str) -> None:
        settled = self.store.settle_arm(arm.id, outcome)
        if settled is None:
            return
        self._cancel_arm_timer(arm.id)
        self._schedule_arm_execution(arm.id)

    def _start_arm_timer(self, arm: Arm) -> None:
        if arm.id in self._arm_timers or self._closing:
            return
        task = asyncio.create_task(self._arm_deadline(arm))
        self._arm_timers[arm.id] = task
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _cancel_arm_timer(self, arm_id: str) -> None:
        task = self._arm_timers.pop(arm_id, None)
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _arm_deadline(self, arm: Arm) -> None:
        try:
            remaining = (
                datetime.fromisoformat(arm.deadline_at) - datetime.now(UTC)
            ).total_seconds()
            if remaining > 0:
                await asyncio.sleep(remaining)
            self._settle_arm(arm, "deadline")
        finally:
            self._arm_timers.pop(arm.id, None)

    def _schedule_arm_execution(self, arm_id: str) -> None:
        if arm_id in self._arm_executions or self._closing:
            return
        self._arm_executions.add(arm_id)
        self._spawn_background(self._execute_arm(arm_id))

    async def _execute_arm(self, arm_id: str) -> None:
        try:
            arm = self.store.start_arm_attempt(arm_id)
            if arm is None:
                return
            details = arm.outcome_json or {}
            env = dict(os.environ)
            env["PATH"] = subprocess_path(env.get("PATH"), arm.path)
            env.update(
                {
                    "DAEMOND_ARM_ID": arm.id,
                    "DAEMOND_WORKER": str(details.get("worker", "")),
                    "DAEMOND_WORKER_ID": arm.worker_id,
                    "DAEMOND_OUTCOME": arm.outcome or "",
                    "DAEMOND_QUEUED": str(details.get("queued", 0)),
                    "DAEMOND_EVENT_ID": str(details.get("event_id", 0)),
                }
            )
            if details.get("error"):
                env["DAEMOND_ERROR"] = str(details["error"])
            else:
                env.pop("DAEMOND_ERROR", None)
            if details.get("tag"):
                env["DAEMOND_TAG"] = str(details["tag"])
            else:
                env.pop("DAEMOND_TAG", None)
            exit_code: int | None = None
            error: JsonObject | None = None
            output = ""
            process: asyncio.subprocess.Process | None = None
            completion: asyncio.Future[Any] | None = None
            readers: list[asyncio.Task[None]] = []
            stdout = bytearray()
            stderr = bytearray()
            try:
                process = await asyncio.create_subprocess_exec(
                    *arm.argv,
                    cwd=arm.cwd,
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
                if process.stdout is None or process.stderr is None:
                    raise RuntimeError("arm subprocess did not attach stdio pipes")
                readers = [
                    asyncio.create_task(self._read_arm_stream(process.stdout, stdout)),
                    asyncio.create_task(self._read_arm_stream(process.stderr, stderr)),
                ]
                completion = asyncio.gather(process.wait(), *readers, return_exceptions=True)
                try:
                    await asyncio.wait_for(
                        asyncio.shield(completion), timeout=ARM_COMMAND_TIMEOUT_SECONDS
                    )
                except TimeoutError:
                    await self._kill_arm_process(process, completion, readers)
                    error = {"code": "timeout", "message": "arm command timed out after 60 seconds"}
                exit_code = process.returncode
                output = (stdout + b"\n" + stderr)[-4096:].decode("utf-8", errors="replace")
            except asyncio.CancelledError:
                if process is not None and completion is not None:
                    await self._kill_arm_process(process, completion, readers)
                raise
            except Exception as failure:
                error = {"code": type(failure).__name__, "message": str(failure)}
            self.store.finish_arm(arm.id, exit_code, error, output)
        finally:
            self._arm_executions.discard(arm_id)

    @staticmethod
    async def _read_arm_stream(stream: asyncio.StreamReader, output: bytearray) -> None:
        while chunk := await stream.read(4096):
            output.extend(chunk)
            if len(output) > 4096:
                del output[:-4096]

    @staticmethod
    async def _kill_arm_process(
        process: asyncio.subprocess.Process,
        completion: asyncio.Future[Any],
        readers: list[asyncio.Task[None]],
    ) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        try:
            await asyncio.wait_for(asyncio.shield(completion), timeout=0.5)
        except TimeoutError:
            for reader in readers:
                reader.cancel()
            await process.wait()
            await completion

    def _budgets(self) -> list[Budget]:
        if self._budgets_cache is None:
            self._budgets_cache = self.store.list_budgets()
        return self._budgets_cache

    def _check_budgets(self, *, name: str, attribution_tag: str | None, provider: Provider) -> None:
        for budget in self._budgets():
            if not budget.matches(name=name, attribution_tag=attribution_tag, provider=provider):
                continue
            spent, _ = self._spend_cache.selector_spend_summary(
                self.store, budget.selector_kind, budget.selector_value, budget.provider
            )
            if spent >= budget.max_usd:
                raise BudgetExceeded(
                    selector_kind=budget.selector_kind,
                    selector_value=budget.selector_value,
                    provider=budget.provider,
                    spent_usd=spent,
                    max_usd=budget.max_usd,
                )

    def _budget_view(self, budget: Budget) -> JsonObject:
        spent, unpriced = self._spend_cache.selector_spend_summary(
            self.store, budget.selector_kind, budget.selector_value, budget.provider
        )
        return {
            **budget.to_dict(),
            "spent_usd": round(spent, 4),
            "exceeded": spent >= budget.max_usd,
            "unpriced_workers": unpriced,
        }

    async def budget_set(
        self,
        *,
        selector_kind: str | SelectorKind,
        selector_value: str,
        max_usd: float,
        provider: str | Provider | None = None,
    ) -> JsonObject:
        kind, value = validated_selector(selector_kind, selector_value)
        provider_kind = Provider(provider) if provider is not None else None
        if (
            isinstance(max_usd, bool)
            or not isinstance(max_usd, (int, float))
            or not math.isfinite(max_usd)
            or max_usd < 0
        ):
            raise ValueError("max_usd must be a non-negative finite number")
        async with self._budget_lock:
            budget = self.store.set_budget(
                selector_kind=kind,
                selector_value=value,
                max_usd=float(max_usd),
                provider=provider_kind,
            )
            self._budgets_cache = None
            return self._budget_view(budget)

    async def budget_list(
        self,
        *,
        selector_kind: str | SelectorKind | None = None,
        selector_value: str | None = None,
        provider: str | Provider | None = None,
    ) -> JsonObject:
        kind: SelectorKind | None = None
        value: str | None = None
        if selector_kind is not None or selector_value is not None:
            if selector_kind is None or selector_value is None:
                raise ValueError("selector_kind and selector_value must both be provided")
            kind, value = validated_selector(selector_kind, selector_value)
        provider_kind = Provider(provider) if provider is not None else None
        budgets = self.store.list_budgets(
            selector_kind=kind, selector_value=value, provider=provider_kind
        )
        return {"budgets": [self._budget_view(budget) for budget in budgets]}

    async def budget_clear(
        self,
        *,
        selector_kind: str | SelectorKind,
        selector_value: str,
        provider: str | Provider | None = None,
    ) -> JsonObject:
        kind, value = validated_selector(selector_kind, selector_value)
        provider_kind = Provider(provider) if provider is not None else None
        async with self._budget_lock:
            cleared = self.store.clear_budget(
                selector_kind=kind, selector_value=value, provider=provider_kind
            )
            self._budgets_cache = None
        return {
            "cleared": cleared,
            "selector_kind": str(kind),
            "selector_value": value,
            "provider": str(provider_kind) if provider_kind is not None else None,
        }

    def _spawn_background(self, coroutine: Any) -> None:
        if self._closing:
            coroutine.close()
            return
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _touch_activity(self, worker_id: str) -> None:
        """Push the idle-timeout deadline out. One live timer task per worker."""
        if self.idle_timeout <= 0 or self._closing:
            return
        self._idle_deadlines[worker_id] = asyncio.get_running_loop().time() + self.idle_timeout
        task = self._idle_tasks.get(worker_id)
        if task is None or task.done():
            task = asyncio.create_task(self._idle_timeout_loop(worker_id))
            self._idle_tasks[worker_id] = task
            self._background.add(task)
            task.add_done_callback(self._background.discard)

    def _cancel_idle_timer(self, worker_id: str) -> None:
        self._idle_deadlines.pop(worker_id, None)
        task = self._idle_tasks.pop(worker_id, None)
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _idle_timeout_loop(self, worker_id: str) -> None:
        """Sleep to the current deadline, rechecking under lock in case it moved."""
        try:
            while True:
                deadline = self._idle_deadlines.get(worker_id)
                if deadline is None:
                    return
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining > 0:
                    await asyncio.sleep(remaining)
                    continue
                lock = self._locks.setdefault(worker_id, asyncio.Lock())
                async with lock:
                    deadline = self._idle_deadlines.get(worker_id)
                    if deadline is not None and deadline - asyncio.get_running_loop().time() > 0:
                        continue
                    self._idle_deadlines.pop(worker_id, None)
                    stopped = await self._expire_idle_timeout(worker_id)
                    if not stopped:
                        self._touch_activity(worker_id)
                if stopped:
                    return
        finally:
            if self._idle_tasks.get(worker_id) is asyncio.current_task():
                self._idle_tasks.pop(worker_id, None)

    async def _expire_idle_timeout(self, worker_id: str) -> bool:
        """Caller must hold the worker's lock. Stop an inactive worker's
        cached adapter, or a running turn whose provider has exited. Never
        create an adapter: only IDLE workers have their adapters reaped."""
        worker = self.store.get_worker(worker_id)
        if worker.state is WorkerState.STOPPED:
            return False
        adapter = self._adapters.get(worker_id)
        if adapter is None:
            return False
        if worker.active_turn_id is not None:
            # A quiet provider may still be working; only a dead one is timed out.
            if await self._adapter_is_alive(adapter):
                return False
            await self._record_provider_exit(worker, adapter)
            worker = self.store.get_worker(worker_id)
        await self._stop_with_adapter(worker, adapter, reason="idle_timeout")
        self.store.append_event(
            worker_id, "worker.idle_timeout", {"idle_timeout_seconds": self.idle_timeout}
        )
        await self._notify_events()
        return True

    def _schedule_adapter_reap(self, worker_id: str) -> None:
        adapter = self._adapters.get(worker_id)
        if adapter is not None:
            self._spawn_background(self._reap_adapter(worker_id, adapter))

    async def _reap_adapter(
        self, worker_id: str, adapter: Any, *, delay: float | None = None
    ) -> None:
        delay = self.idle_provider_lease if delay is None else delay
        if delay > 0:
            await asyncio.sleep(delay)
        lock = self._locks.setdefault(worker_id, asyncio.Lock())
        async with lock:
            worker = self.store.get_worker(worker_id)
            if (
                worker.state not in (WorkerState.IDLE, WorkerState.FAILED)
                or self.store.pending_messages(worker_id)
                or self._adapters.get(worker_id) is not adapter
            ):
                return
            stop = getattr(adapter, "stop", None)
            if stop is not None:
                result = stop()
                if inspect.isawaitable(result):
                    await result
            self._adapters.pop(worker_id, None)
            self._native_adapters.discard(worker_id)

    @staticmethod
    def _persisted_identity(worker: Worker) -> JsonObject:
        return worker.provider_identity | {
            "provider_session_id": worker.provider_session_id,
            "active_turn_id": worker.active_turn_id,
            "process": worker.process,
        }

    def _persist_adapter_identity(self, worker_id: str, adapter: Any) -> None:
        identity = getattr(adapter, "identity", None)
        if not isinstance(identity, Mapping):
            return
        persisted = dict(identity)
        worker = self.store.get_worker(worker_id)
        self.store.update_worker(
            worker_id,
            provider_identity=persisted or worker.provider_identity,
            provider_session_id=self._session_id(persisted) or worker.provider_session_id,
        )

    async def _start_adapter(self, worker: Worker, adapter: Any, message: InboxMessage) -> Any:
        return await adapter.start(message.body if worker.id in self._native_adapters else message)

    async def _steer_adapter(self, worker: Worker, adapter: Any, message: InboxMessage) -> Any:
        return await adapter.steer(message.body if worker.id in self._native_adapters else message)

    @staticmethod
    def _ack_accepted(ack: Any) -> bool:
        return bool(getattr(ack, "accepted", False))

    @staticmethod
    def _ack_detail(ack: Any) -> JsonObject:
        detail = getattr(ack, "provider_ack", None)
        if detail is None:
            detail = getattr(ack, "detail", {})
        return dict(detail or {})

    @classmethod
    def _normalize_ack(
        cls, ack: Any, *, result_override: DeliveryResult | None = None
    ) -> DeliveryAck:
        raw_result = getattr(ack, "result", None) or getattr(ack, "delivery", None)
        if not isinstance(raw_result, str):
            raise ValueError("provider acknowledgement omitted its delivery result")
        result = result_override or DeliveryResult(raw_result)
        identity = getattr(ack, "provider_identity", None) or {}
        if not isinstance(identity, Mapping):
            identity = {}
        return DeliveryAck(
            accepted=True,
            result=result,
            provider_session_id=(
                getattr(ack, "provider_session_id", None)
                or identity.get("provider_session_id")
                or identity.get("session_id")
                or identity.get("thread_id")
            ),
            provider_identity=dict(identity),
            active_turn_id=(
                getattr(ack, "active_turn_id", None)
                or identity.get("active_turn_id")
                or identity.get("turn_id")
            ),
            provider_ack=cls._ack_detail(ack),
        )

    @classmethod
    def _terminal_matches_ack(cls, event: Event | None, ack: DeliveryAck) -> bool:
        if event is None:
            return False
        if ack.active_turn_id is None:
            return True
        event_turn_id = cls._event_turn_id(event)
        return event_turn_id == ack.active_turn_id

    @staticmethod
    def _event_turn_id(event: Event) -> str | None:
        value = event.payload.get("active_turn_id") or event.payload.get("turn_id")
        return str(value) if value else None

    @staticmethod
    def _session_id(identity: Mapping[str, Any]) -> str | None:
        value = (
            identity.get("provider_session_id")
            or identity.get("session_id")
            or identity.get("thread_id")
            or identity.get("conversation_id")
        )
        return str(value) if value else None
