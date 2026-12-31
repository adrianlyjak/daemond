from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class Provider(StrEnum):
    CLAUDE = "claude"
    CODEX = "codex"
    AGY = "agy"


class ReasoningEffort(StrEnum):
    """Every reasoning effort either provider accepts."""

    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


REASONING_EFFORTS: dict[Provider, tuple[ReasoningEffort, ...]] = {
    # Codex app-server ``turn/start`` effort.
    Provider.CODEX: (
        ReasoningEffort.MINIMAL,
        ReasoningEffort.LOW,
        ReasoningEffort.MEDIUM,
        ReasoningEffort.HIGH,
        ReasoningEffort.XHIGH,
    ),
    # Antigravity CLI ``--effort``.
    Provider.AGY: (
        ReasoningEffort.LOW,
        ReasoningEffort.MEDIUM,
        ReasoningEffort.HIGH,
        ReasoningEffort.XHIGH,
        ReasoningEffort.MAX,
    ),
    # Claude CLI ``--effort``.
    Provider.CLAUDE: (
        ReasoningEffort.LOW,
        ReasoningEffort.MEDIUM,
        ReasoningEffort.HIGH,
        ReasoningEffort.XHIGH,
        ReasoningEffort.MAX,
    ),
}


PROVIDER_SESSION_KIND: dict[Provider, str] = {
    # The identifier a provider's own logs record for the same conversation:
    # Claude writes ``session_id`` into its transcript, Codex writes the thread
    # ID into its rollout file. This is the join key an outside usage collector
    # uses to match a native session to an Daemond worker.
    Provider.CLAUDE: "claude_session_id",
    Provider.CODEX: "codex_thread_id",
    # agy names its conversation directory after this ID.
    Provider.AGY: "agy_conversation_id",
}

DISPATCHER_ENVIRONMENT: tuple[tuple[str, str], ...] = (
    # The variable a coding agent exports into the shell it runs commands in,
    # and the session kind that variable holds. ``daemond spawn`` runs in that
    # shell, so its own environment names the session that dispatched the
    # worker. Both are set per session by the agent itself, so a worker never
    # inherits one: ``provider_environment`` strips both before a provider
    # process starts, which is what keeps this read unambiguous.
    ("CLAUDE_CODE_SESSION_ID", "claude_session_id"),
    ("CODEX_THREAD_ID", "codex_thread_id"),
)

TURN_TERMINAL_KINDS: tuple[str, ...] = ("turn.completed", "turn.failed", "turn.interrupted")

MAX_ATTRIBUTION_TAG_LENGTH = 128

MAX_SESSION_ID_LENGTH = 256


class WorkerState(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    INTERRUPTED = "interrupted"
    FAILED = "failed"
    STOPPED = "stopped"


class SelectorKind(StrEnum):
    TAG = "tag"
    PREFIX = "prefix"


class DaemondError(Exception):
    code: str


class BudgetExceeded(DaemondError):
    code = "budget_exceeded"

    def __init__(
        self,
        *,
        selector_kind: SelectorKind,
        selector_value: str,
        provider: Provider | None,
        spent_usd: float,
        max_usd: float,
    ) -> None:
        self.selector_kind = selector_kind
        self.selector_value = selector_value
        self.provider = provider
        self.spent_usd = spent_usd
        self.max_usd = max_usd
        scope = f"{selector_kind.value}={selector_value!r}"
        if provider is not None:
            scope += f" provider={provider.value}"
        super().__init__(
            f"budget exceeded for {scope}: estimated spend ${spent_usd:.4f} "
            f"reached cap ${max_usd:.4f}"
        )


class LimitExceeded(DaemondError):
    code = "limit_exceeded"

    def __init__(self, *, tag: str, active_count: int, max_active: int) -> None:
        self.tag = tag
        self.active_count = active_count
        self.max_active = max_active
        super().__init__(
            f"concurrency limit exceeded for tag={tag!r}: "
            f"{active_count} active worker(s) at max_active={max_active}"
        )


class NameTaken(DaemondError):
    code = "name_taken"

    def __init__(
        self,
        name: str,
        worker_id: str,
        state: WorkerState,
        dispatcher_session_id: str | None,
        dispatcher_session_kind: str | None,
        updated_at: str,
    ) -> None:
        self.name = name
        self.worker_id = worker_id
        self.state = state
        self.dispatcher_session_id = dispatcher_session_id
        self.dispatcher_session_kind = dispatcher_session_kind
        self.updated_at = updated_at
        dispatcher = (
            f"dispatcher {dispatcher_session_kind} {dispatcher_session_id}"
            if dispatcher_session_id is not None
            else "no dispatcher"
        )
        super().__init__(
            f"worker name {name!r} is taken by worker {worker_id} "
            f"({state}, updated {updated_at}, {dispatcher}); "
            "send to it to resume it, or spawn under another name"
        )


class MessageMode(StrEnum):
    AUTO = "auto"
    STEER = "steer"
    NEXT = "next"
    INTERRUPT = "interrupt"


class DeliveryState(StrEnum):
    ACCEPTED = "accepted"
    DELIVERING = "delivering"
    DELIVERED = "delivered"
    QUEUED = "queued"
    FAILED = "failed"
    AMBIGUOUS = "ambiguous"


class UsageBasis(StrEnum):
    """How a provider's numbers combine with the ones around them."""

    #: The report covers work not covered by any other report with this key.
    INCREMENTAL = "incremental"
    #: The report restates a running counter, so only the newest one counts.
    CUMULATIVE = "cumulative"


class UsageScope(StrEnum):
    TURN = "turn"
    SESSION = "session"


class DeliveryResult(StrEnum):
    NEW_TURN = "new_turn"
    ACTIVE_TURN_STEER = "active_turn_steer"
    TERMINAL_INPUT = "terminal_input"
    INTERRUPTED_REPLACEMENT = "interrupted_replacement"
    QUEUED = "queued"
    FAILED = "failed"
    AMBIGUOUS = "ambiguous"


JsonObject = dict[str, Any]


def provider_failure_message(payload: Mapping[str, Any]) -> str | None:
    """Find a provider's failure sentence in its known event shapes."""

    turn = payload.get("turn")
    turn_error = turn.get("error") if isinstance(turn, Mapping) else None
    error = payload.get("error")
    candidates = (
        turn_error.get("message") if isinstance(turn_error, Mapping) else None,
        error.get("message") if isinstance(error, Mapping) else None,
        error,
        payload.get("message"),
    )
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def validated_config(provider: Provider, config: JsonObject | None) -> JsonObject:
    """Reject provider-specific options a worker could not honor.

    Runs before the worker row exists so a bad ``--reasoning-effort`` never
    creates a worker that silently ignores it. The two providers accept
    overlapping but different effort levels.
    """

    checked = dict(config or {})
    if "acp_command" in checked:
        command = checked["acp_command"]
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(part, str) and part for part in command)
        ):
            raise ValueError("acp_command must be a non-empty list of strings")
    if "path" in checked:
        path_value = checked["path"]
        if not isinstance(path_value, str) or not path_value or "\0" in path_value:
            raise ValueError("path must be a non-empty string without NUL bytes")
    if "model" in checked and checked["model"] is not None:
        model_value = checked["model"]
        if not isinstance(model_value, str) or not model_value.strip() or "\0" in model_value:
            raise ValueError("model must be a non-empty string without NUL bytes")
    if "system_prompt" in checked:
        system_prompt = checked["system_prompt"]
        if not isinstance(system_prompt, str) or not system_prompt.strip() or "\0" in system_prompt:
            raise ValueError("system_prompt must be a non-empty string without NUL bytes")
    if "bare" in checked and not isinstance(checked["bare"], bool):
        raise ValueError(f"bare must be a boolean: {checked['bare']!r}")
    if "stop_on_finish" in checked and not isinstance(checked["stop_on_finish"], bool):
        raise ValueError(f"stop_on_finish must be a boolean: {checked['stop_on_finish']!r}")
    if checked.get("trust_workspace") and provider not in (Provider.CLAUDE, Provider.AGY):
        raise ValueError(
            f"trust_workspace is only supported for claude and agy workers, not {provider}"
        )
    if provider is Provider.AGY:
        # agy has one permission control, and a worker always skips its prompts.
        for key in ("permission_mode", "sandbox", "approval_policy"):
            if key in checked:
                raise ValueError(f"{key} is not supported for agy workers")
    if provider is Provider.CODEX:
        sandbox = checked.get("sandbox")
        approval = checked.get("approval_policy")
        valid_sandboxes = ("read-only", "workspace-write", "danger-full-access")
        valid_approvals = ("never", "on-request", "on-failure", "untrusted")
        if sandbox is not None and (not isinstance(sandbox, str) or sandbox not in valid_sandboxes):
            raise ValueError(
                f"invalid sandbox for codex: {sandbox!r} "
                f"(expected one of: {', '.join(valid_sandboxes)})"
            )
        if approval is not None and (
            not isinstance(approval, str) or approval not in valid_approvals
        ):
            raise ValueError(
                f"invalid approval_policy for codex: {approval!r} "
                f"(expected one of: {', '.join(valid_approvals)})"
            )
        effective_sandbox = sandbox or "danger-full-access"
        effective_approval = approval or "never"
        if effective_sandbox == "danger-full-access" and effective_approval != "never":
            raise ValueError(
                "codex sandbox 'danger-full-access' requires approval_policy 'never' under ACP"
            )
    if "compact_tokens" in checked:
        if provider is not Provider.CLAUDE:
            raise ValueError(f"compact_tokens is only supported for claude workers, not {provider}")
        limit = checked["compact_tokens"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"compact_tokens must be a non-negative integer: {limit!r}")
    effort = checked.get("reasoning_effort")
    if effort is None:
        return checked
    accepted = REASONING_EFFORTS[provider]
    if not isinstance(effort, str) or effort not in set(accepted):
        allowed = ", ".join(item.value for item in accepted)
        raise ValueError(
            f"invalid reasoning_effort for {provider}: {effort!r} (expected one of: {allowed})"
        )
    checked["reasoning_effort"] = str(ReasoningEffort(effort))
    return checked


def validated_attribution_tag(tag: str | None) -> str | None:
    """Reject a tag a downstream consumer could not group or export safely.

    The tag is copied into the provider process environment, so it stays a
    single short line. An empty tag means "no attribution" rather than a tag
    that is the empty string.
    """

    if tag is None:
        return None
    if not isinstance(tag, str):
        raise ValueError(f"attribution tag must be a string: {tag!r}")
    cleaned = tag.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_ATTRIBUTION_TAG_LENGTH:
        raise ValueError(
            f"attribution tag is longer than {MAX_ATTRIBUTION_TAG_LENGTH} characters: {cleaned!r}"
        )
    if any(character.isspace() and character != " " for character in cleaned):
        raise ValueError(f"attribution tag must be a single line: {tag!r}")
    if any(ord(character) < 0x20 for character in cleaned):
        raise ValueError(f"attribution tag must not contain control characters: {tag!r}")
    return cleaned


def dispatcher_from_environment(
    environment: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """The session that ran this process, read from the process environment.

    The id and the kind travel together: a kind names how to read the id, so
    this returns both or neither. ``(None, None)`` means no coding agent is in
    the ancestry — a worker spawned from a plain shell, a cron job, or a script
    has no dispatcher, and guessing one would attribute its cost to whoever
    happened to be nearby. An id that is not a single short token is treated
    the same way, since nothing downstream could join on it.
    """

    environment = os.environ if environment is None else environment
    for variable, kind in DISPATCHER_ENVIRONMENT:
        value = (environment.get(variable) or "").strip()
        if not value or len(value) > MAX_SESSION_ID_LENGTH:
            continue
        if any(ord(character) < 0x20 or character.isspace() for character in value):
            continue
        return value, kind
    return None, None


def resolve_executable_path(path: str) -> str:
    """Resolve an executable's parent directory while keeping the binary name."""
    target = Path(path)
    try:
        return str(target.parent.resolve() / target.name)
    except OSError:
        return os.path.abspath(path)


def subprocess_path(
    base_path: str | None,
    caller_path: str | None = None,
    *,
    home: Path | None = None,
) -> str:
    """Build a deduplicated PATH: caller entries, user bins, then base/defpath."""
    resolved_home = Path.home() if home is None else home
    entries = [
        *(caller_path.split(os.pathsep) if caller_path else ()),
        str(resolved_home / ".local" / "bin"),
        str(resolved_home / ".bin"),
        *(base_path or os.defpath).split(os.pathsep),
    ]
    return os.pathsep.join(dict.fromkeys(e for e in entries if e))


def capture_caller_path(environ: Mapping[str, str] | None = None) -> str | None:
    """Capture the caller's PATH, inserting a durable ``node`` parent dir if symlinked."""
    raw = (os.environ if environ is None else environ).get("PATH") or ""
    entries = list(dict.fromkeys(os.path.abspath(e) for e in raw.split(os.pathsep) if e))
    if not entries:
        return None
    if found := shutil.which("node", path=os.pathsep.join(entries)):
        found_path = Path(found)
        try:
            durable = str(found_path.resolve().parent)
        except OSError:
            durable = ""
        if durable and durable not in entries:
            parent = str(found_path.parent)
            idx = entries.index(parent) + 1 if parent in entries else len(entries)
            entries.insert(idx, durable)
    return os.pathsep.join(entries)


def provider_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """A provider process environment with no dispatcher identity in it.

    The daemon is long-lived and shared, so whatever session happened to start
    it stays in its environment and would otherwise be inherited by every
    worker it launches. A Codex worker that ran ``daemond spawn`` would then
    report that stale session as the dispatcher instead of its own thread.
    Both agents set their own variable per session, so removing the inherited
    one costs nothing and leaves each worker naming only itself.
    """

    stripped = dict(environment)
    for variable, _ in DISPATCHER_ENVIRONMENT:
        stripped.pop(variable, None)
    return stripped


@dataclass(frozen=True, slots=True)
class Worker:
    id: str
    name: str
    provider: Provider
    workspace: str
    state: WorkerState
    config: JsonObject = field(default_factory=dict)
    attribution_tag: str | None = None
    dispatcher_session_id: str | None = None
    dispatcher_session_kind: str | None = None
    provider_session_id: str | None = None
    provider_identity: JsonObject = field(default_factory=dict)
    active_turn_id: str | None = None
    process: JsonObject | None = None
    created_at: str = ""
    updated_at: str = ""
    last_error: JsonObject | None = None
    context_tokens: int | None = None
    context_window: int | None = None

    def to_dict(self) -> JsonObject:
        data = asdict(self)
        config = dict(self.config)
        system_prompt = config.pop("system_prompt", None)
        has_system_prompt = isinstance(system_prompt, str) and bool(system_prompt)
        data["config"] = config
        data["has_system_prompt"] = has_system_prompt
        data["system_prompt_chars"] = len(system_prompt) if has_system_prompt else 0
        data["reasoning_effort"] = config.get("reasoning_effort")
        return data


@dataclass(frozen=True, slots=True)
class Arm:
    id: str
    worker_id: str
    argv: list[str]
    cwd: str
    deadline_at: str
    created_at: str
    state: str
    outcome: str | None = None
    outcome_json: JsonObject | None = None
    settled_at: str | None = None
    attempt_started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    error_json: JsonObject | None = None
    output: str | None = None
    path: str | None = None

    def to_dict(self) -> JsonObject:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class InboxMessage:
    id: str
    worker_id: str
    mode: MessageMode
    body: str
    state: DeliveryState
    result: DeliveryResult | None = None
    provider_ack: JsonObject | None = None
    error: JsonObject | None = None
    accepted_at: str = ""
    delivering_at: str | None = None
    delivered_at: str | None = None

    def to_dict(self) -> JsonObject:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Event:
    id: int
    worker_id: str
    message_id: str | None
    kind: str
    payload: JsonObject
    created_at: str

    def to_dict(self) -> JsonObject:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class UsageReport:
    """One provider token report, normalized but not re-derived."""

    id: int
    worker_id: str
    message_id: str | None
    event_id: int | None
    provider: Provider
    scope: UsageScope
    basis: UsageBasis
    report_key: str
    counters: JsonObject
    source: JsonObject
    created_at: str

    def to_dict(self) -> JsonObject:
        return asdict(self)


def attribution_record(worker: Worker) -> JsonObject:
    """The identity an outside usage collector needs to join to this worker.

    ``provider_session_*`` point down at the session the worker itself runs;
    ``dispatcher_session_*`` point up at the session that spawned it, so a
    collector can attach a worker's cost to the work that asked for it.
    """

    return {
        "worker_id": worker.id,
        "worker_name": worker.name,
        "tag": worker.attribution_tag,
        "provider": str(worker.provider),
        "provider_session_id": worker.provider_session_id,
        "provider_session_kind": PROVIDER_SESSION_KIND[worker.provider],
        "dispatcher_session_id": worker.dispatcher_session_id,
        "dispatcher_session_kind": worker.dispatcher_session_kind,
    }


@dataclass(frozen=True, slots=True)
class DeliveryAck:
    accepted: bool
    result: DeliveryResult
    provider_session_id: str | None = None
    provider_identity: JsonObject = field(default_factory=dict)
    active_turn_id: str | None = None
    provider_ack: JsonObject = field(default_factory=dict)
    error: JsonObject | None = None
    retry_as_new_turn: bool = False

    def to_dict(self) -> JsonObject:
        return asdict(self)


def validated_selector(
    selector_kind: str | SelectorKind, selector_value: str
) -> tuple[SelectorKind, str]:
    kind = SelectorKind(selector_kind)
    if not isinstance(selector_value, str) or not selector_value.strip() or "\0" in selector_value:
        raise ValueError(f"{kind.value} selector must be a non-empty string without NUL bytes")
    if kind is SelectorKind.TAG:
        tag = validated_attribution_tag(selector_value)
        if tag is None:
            raise ValueError("tag selector must be non-empty")
        return kind, tag
    if len(selector_value) > MAX_ATTRIBUTION_TAG_LENGTH:
        raise ValueError(f"prefix selector exceeds {MAX_ATTRIBUTION_TAG_LENGTH} characters")
    return kind, selector_value


@dataclass(frozen=True, slots=True)
class Budget:
    id: str
    selector_kind: SelectorKind
    selector_value: str
    provider: Provider | None
    max_usd: float
    created_at: str
    updated_at: str

    def matches(self, *, name: str, attribution_tag: str | None, provider: Provider) -> bool:
        if self.provider is not None and provider is not self.provider:
            return False
        if self.selector_kind is SelectorKind.TAG:
            return attribution_tag == self.selector_value
        return name.startswith(self.selector_value)

    def to_dict(self) -> JsonObject:
        return {
            "id": self.id,
            "selector_kind": str(self.selector_kind),
            "selector_value": self.selector_value,
            "provider": str(self.provider) if self.provider is not None else None,
            "max_usd": self.max_usd,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class ReconcileResult:
    state: WorkerState
    provider_session_id: str | None = None
    active_turn_id: str | None = None
    process: JsonObject | None = None
    detail: JsonObject = field(default_factory=dict)
