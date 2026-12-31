"""Unified ACP (Agent Client Protocol) provider adapter for agy, Claude, and Codex."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daemond import __version__
from daemond.protocol import ProviderError

from ..models import Provider, provider_environment, subprocess_path
from .acp_client import AcpClient, AcpProtocolError, AcpResponseError
from .base import (
    DeliveryAck,
    EventSink,
    ProviderCapabilities,
    ProviderEvent,
    ReconcileResult,
)
from .process import is_owned_process, process_start, terminate_owned_process
from .tasks import cancel_observer

ACP_PROTOCOL_VERSION = 1
DEFAULT_COMPACT_TOKENS = 400_000
DEFAULT_SANDBOX = "danger-full-access"
DEFAULT_APPROVAL_POLICY = "never"

INITIALIZE_TIMEOUT_SECONDS = 60.0
SESSION_SETUP_TIMEOUT_SECONDS = 60.0
STEER_RPC_TIMEOUT_SECONDS = 30.0
INTERRUPT_TIMEOUT_SECONDS = 15.0
SESSION_CLOSE_TIMEOUT_SECONDS = 3.0
COMPACT_TIMEOUT_SECONDS = 600.0
STEER_METHOD = "_session/steering"

_STRIPPED_API_KEYS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "CODEX_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
)

CLAUDE_BARE_TOOLS: tuple[str, ...] = ("Bash", "Read", "Edit", "Write", "Glob", "Grep")

BARE_CODEX_CONFIG_TOML = (
    "project_doc_max_bytes = 0\n"
    'web_search = "disabled"\n\n'
    "[skills]\n"
    "include_instructions = false\n\n"
    "[agents]\n"
    "enabled = false\n\n"
    "[tools.update_plan]\n"
    "enabled = false\n\n"
    "[tools.experimental_request_user_input]\n"
    "enabled = false\n\n"
    "[features]\n"
    "apps = false\n"
    "plugins = false\n"
    "memories = false\n"
    "image_generation = false\n"
    "sleep_tool = false\n"
    "goals = false\n"
    "hooks = false\n"
    "browser_use = false\n"
    "computer_use = false\n"
    "in_app_browser = false\n"
    "tool_suggest = false\n"
    "pets = false\n"
)


@dataclass(frozen=True, slots=True)
class AcpProviderProfile:
    provider: Provider
    live_steer: bool
    session_id_key: str
    effort_config_ids: tuple[str, ...]
    env_bin_var: str
    npm_binary: str | None
    npm_package: str | None


PROFILES: dict[Provider, AcpProviderProfile] = {
    Provider.AGY: AcpProviderProfile(
        provider=Provider.AGY,
        live_steer=False,
        session_id_key="conversation_id",
        effort_config_ids=("thought_level", "effort", "reasoning_effort"),
        env_bin_var="DAEMOND_AGY_ACP_BIN",
        npm_binary=None,
        npm_package=None,
    ),
    Provider.CLAUDE: AcpProviderProfile(
        provider=Provider.CLAUDE,
        live_steer=True,
        session_id_key="session_id",
        effort_config_ids=("effort", "thought_level", "reasoning_effort"),
        env_bin_var="DAEMOND_CLAUDE_ACP_BIN",
        npm_binary="claude-agent-acp",
        npm_package="@agentclientprotocol/claude-agent-acp",
    ),
    Provider.CODEX: AcpProviderProfile(
        provider=Provider.CODEX,
        live_steer=True,
        session_id_key="thread_id",
        effort_config_ids=("reasoning_effort", "effort", "thought_level"),
        env_bin_var="DAEMOND_CODEX_ACP_BIN",
        npm_binary="codex-acp",
        npm_package="@agentclientprotocol/codex-acp",
    ),
}


def default_acp_bin_dir() -> Path:
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else Path.home() / ".local" / "share"
    return base / "daemond" / "acp" / "node_modules" / ".bin"


def _resolved_home(
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    if home is not None:
        return home
    if env is not None and env.get("HOME"):
        return Path(env["HOME"]).expanduser()
    return Path.home()


def default_bare_dir(
    provider: Provider,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    source = os.environ if env is None else env
    if override := source.get("DAEMOND_BARE_ROOT"):
        return Path(override).expanduser() / provider.value
    xdg_data = source.get("XDG_DATA_HOME")
    resolved_home = _resolved_home(env, home)
    base = Path(xdg_data).expanduser() if xdg_data else resolved_home / ".local" / "share"
    return base / "daemond" / "bare" / provider.value


def _ensure_auth_symlink(link_path: Path, source_path: Path) -> None:
    if not source_path.exists():
        return
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.readlink() == source_path:
            return
        link_path.unlink()
    elif link_path.exists():
        try:
            if link_path.stat().st_mtime >= source_path.stat().st_mtime:
                return
        except OSError:
            pass
        link_path.unlink()
    with contextlib.suppress(FileExistsError):
        link_path.symlink_to(source_path)


def _ensure_shared_lock_symlink(link_path: Path, source_path: Path) -> None:
    """Share one real lockfile inode across bare and full CODEX_HOME directories."""

    source_path.parent.mkdir(parents=True, exist_ok=True)
    if not source_path.exists():
        fd = os.open(source_path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.readlink() == source_path:
            return
        link_path.unlink()
    elif link_path.exists():
        link_path.unlink()
    with contextlib.suppress(FileExistsError):
        link_path.symlink_to(source_path)


def ensure_bare_codex_home(
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Prepare a durable bare CODEX_HOME with shared auth + lock symlinks and minimal tools."""

    resolved_home = _resolved_home(env, home)
    real_codex = resolved_home / ".codex"
    bare_dir = default_bare_dir(Provider.CODEX, env=env, home=resolved_home)
    bare_dir.mkdir(parents=True, exist_ok=True)
    real_auth = real_codex / "auth.json"
    _ensure_auth_symlink(bare_dir / "auth.json", real_auth)
    if real_auth.exists():
        _ensure_shared_lock_symlink(bare_dir / "auth.lock", real_codex / "auth.lock")
        _ensure_shared_lock_symlink(bare_dir / "auth.json.lock", real_codex / "auth.json.lock")
    config_path = bare_dir / "config.toml"
    if (
        not config_path.is_file()
        or config_path.read_text(encoding="utf-8") != BARE_CODEX_CONFIG_TOML
    ):
        tmp_path = bare_dir / f".config.toml.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        tmp_path.write_text(BARE_CODEX_CONFIG_TOML, encoding="utf-8")
        tmp_path.replace(config_path)
    return bare_dir


def ensure_bare_agy_dir(
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Prepare a durable bare agy --gemini-dir with only the OAuth token symlinked."""

    resolved_home = _resolved_home(env, home)
    bare_dir = default_bare_dir(Provider.AGY, env=env, home=resolved_home)
    cli_dir = bare_dir / "antigravity-cli"
    cli_dir.mkdir(parents=True, exist_ok=True)
    _ensure_auth_symlink(
        cli_dir / "antigravity-oauth-token",
        resolved_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token",
    )
    return bare_dir


def codex_environment(source: Mapping[str, str]) -> dict[str, str]:
    """Keep normal Codex state while detaching from an Omnigent session bridge."""

    env = provider_environment(source)
    codex_home = env.get("CODEX_HOME")
    if codex_home:
        omnigent_homes = Path.home() / ".omnigent" / "codex-native"
        if Path(codex_home).expanduser().resolve().is_relative_to(omnigent_homes.resolve()):
            env.pop("CODEX_HOME")
    return env


def find_acp_command(
    provider: Provider,
    config: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
) -> list[str] | None:
    """Resolve the stdio ACP server command for ``provider``, or None if absent."""

    raw_cmd = config.get("acp_command")
    if isinstance(raw_cmd, list) and raw_cmd and all(isinstance(item, str) for item in raw_cmd):
        return list(raw_cmd)

    source_env = os.environ if env is None else env
    profile = PROFILES[provider]
    if override := source_env.get(profile.env_bin_var):
        if provider is Provider.AGY:
            cmd = [override, "acp", "--dangerously-skip-permissions"]
            if config.get("bare"):
                bare_dir = ensure_bare_agy_dir(env=source_env)
                cmd.extend(
                    ["--gemini-dir", str(bare_dir), "--include-default-customizations=false"]
                )
            return cmd
        return [override]

    if provider is Provider.AGY:
        agy_bin = str(config.get("agy_path") or shutil.which("agy") or "agy")
        cmd = [agy_bin, "acp", "--dangerously-skip-permissions"]
        if config.get("bare"):
            bare_dir = ensure_bare_agy_dir(env=source_env)
            cmd.extend(["--gemini-dir", str(bare_dir), "--include-default-customizations=false"])
        return cmd

    if profile.npm_binary is None:
        raise RuntimeError(f"provider {provider.value} has no configured ACP binary")
    if found := shutil.which(profile.npm_binary):
        return [found]
    pinned = default_acp_bin_dir() / profile.npm_binary
    if pinned.is_file() and os.access(pinned, os.X_OK):
        return [str(pinned)]
    return None


def resolve_acp_command(
    provider: Provider,
    config: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Resolve the stdio ACP server command for ``provider`` or raise ProviderError."""

    if command := find_acp_command(provider, config, env=env):
        return command
    profile = PROFILES[provider]
    pinned = default_acp_bin_dir() / str(profile.npm_binary)
    raise ProviderError(
        f"{profile.npm_binary} not found on PATH or at {pinned}; install "
        f"{profile.npm_package} locally or set {profile.env_bin_var}",
        ambiguous=False,
    )


def _codex_initial_mode(config: Mapping[str, Any]) -> str:
    sandbox = str(config.get("sandbox") or DEFAULT_SANDBOX)
    approval = str(config.get("approval_policy") or DEFAULT_APPROVAL_POLICY)
    if sandbox == "read-only":
        return "read-only"
    if sandbox == "workspace-write":
        return "workspace-write" if approval != "never" else "agent"
    if sandbox == "danger-full-access" and approval == "never":
        return "agent-full-access"
    raise ProviderError(
        f"unsupported Codex sandbox/approval combination: sandbox={sandbox!r}, "
        f"approval_policy={approval!r}",
        ambiguous=False,
    )


def build_acp_environment(
    provider: Provider,
    worker_id: str,
    config: Mapping[str, Any],
    *,
    source: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a subscription-authenticated, dispatcher-clean env for one ACP server."""

    base = os.environ if source is None else source
    env = codex_environment(base) if provider is Provider.CODEX else provider_environment(base)
    for key in _STRIPPED_API_KEYS:
        env.pop(key, None)
    env["PATH"] = subprocess_path(
        env.get("PATH"),
        config.get("path") if isinstance(config.get("path"), str) else None,
    )
    if provider is Provider.CLAUDE:
        env.pop("CLAUDECODE", None)
        claude_bin = config.get("claude_path") or shutil.which("claude")
        if isinstance(claude_bin, str) and claude_bin:
            env["CLAUDE_CODE_EXECUTABLE"] = claude_bin
    elif provider is Provider.CODEX:
        codex_bin = config.get("codex_path") or shutil.which("codex")
        if isinstance(codex_bin, str) and codex_bin:
            env["CODEX_PATH"] = codex_bin
        env["INITIAL_AGENT_MODE"] = _codex_initial_mode(config)
        if config.get("bare"):
            env["CODEX_HOME"] = str(ensure_bare_codex_home(env=base))
    env["DAEMOND_WORKER_ID"] = worker_id
    if tag := config.get("attribution_tag"):
        env["DAEMOND_ATTRIBUTION_TAG"] = str(tag)
    return env


def _find_config_option(
    options: Any, *, categories: tuple[str, ...], ids: tuple[str, ...]
) -> dict[str, Any] | None:
    if not isinstance(options, list):
        return None
    for entry in options:
        if isinstance(entry, dict) and (
            entry.get("category") in categories or entry.get("id") in ids
        ):
            return entry
    return None


def _option_values(option: Mapping[str, Any]) -> set[str]:
    values: set[str] = set()
    raw = option.get("options")
    if not isinstance(raw, list):
        return values
    for item in raw:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("value"), str):
            values.add(item["value"])
        if isinstance(grouped := item.get("options"), list):
            for nested in grouped:
                if isinstance(nested, dict) and isinstance(nested.get("value"), str):
                    values.add(nested["value"])
    return values


def _available_model_ids(session_result: Mapping[str, Any]) -> set[str]:
    models = session_result.get("models")
    available = models.get("availableModels") if isinstance(models, Mapping) else None
    if not isinstance(available, list):
        return set()
    return {
        item["modelId"]
        for item in available
        if isinstance(item, Mapping) and isinstance(item.get("modelId"), str)
    }


def _compact_update(update: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(update.get("sessionUpdate") or update.get("type") or "unknown")
    payload: dict[str, Any] = {"sessionUpdate": kind}
    for key in (
        "toolCallId",
        "title",
        "kind",
        "status",
        "used",
        "size",
        "modeId",
        "currentModeId",
    ):
        if key in update and update[key] is not None:
            payload[key] = update[key]
    return payload


class AcpAdapter:
    """Unified ProviderAdapter driving agy, Claude, and Codex over stdio ACP."""

    def __init__(
        self,
        worker_id: str,
        workspace: Path,
        persisted_identity: Mapping[str, Any],
        config: Mapping[str, Any],
        event_sink: EventSink,
        *,
        provider: Provider | str | None = None,
    ) -> None:
        raw_provider = (
            provider or config.get("provider") or persisted_identity.get("provider") or ""
        )
        self.provider = Provider(str(raw_provider))
        self._profile = PROFILES[self.provider]
        self.capabilities = ProviderCapabilities(
            live_steer=self._profile.live_steer,
            explicit_interrupt=True,
            cold_resume=True,
        )
        self.worker_id = worker_id
        self.workspace = workspace.resolve()
        self.config = dict(config)
        self._event_sink = event_sink

        session_id = (
            persisted_identity.get("provider_session_id")
            or persisted_identity.get(self._profile.session_id_key)
            or persisted_identity.get("session_id")
            or persisted_identity.get("thread_id")
            or persisted_identity.get("conversation_id")
        )
        self._session_id: str | None = str(session_id) if session_id else None
        fork_source = persisted_identity.get("fork_source_session_id")
        self._fork_source_session_id: str | None = str(fork_source) if fork_source else None
        active_turn_id = persisted_identity.get("active_turn_id")
        self._active_turn_id: str | None = str(active_turn_id) if active_turn_id else None
        pid = persisted_identity.get("pid")
        self._owned_pid: int | None = pid if isinstance(pid, int) and pid > 1 else None
        started_at = persisted_identity.get("process_start")
        self._process_start: str | None = str(started_at) if started_at else None
        owner_uid = persisted_identity.get("owner_uid")
        self._owner_uid: int | None = owner_uid if isinstance(owner_uid, int) else None
        pid_marker = persisted_identity.get("pid_marker")
        self._pid_marker: str | None = str(pid_marker) if pid_marker else None

        self._client: AcpClient | None = None
        self._events_task: asyncio.Task[None] | None = None
        self._turn_task: asyncio.Task[None] | None = None
        self._delivery_lock = asyncio.Lock()
        self._session_loaded = False
        self._suppressing_replay = False
        self._compacting = False
        self._saw_compact_usage = False
        self._stopping = False
        self._supports_resume = False
        self._supports_load = False
        self._supports_close = False
        self._supports_fork = False
        self._supports_steering = False
        self._supports_system_prompt = False
        raw_system_prompt = self.config.get("system_prompt")
        self._system_prompt: str | None = (
            raw_system_prompt
            if isinstance(raw_system_prompt, str) and raw_system_prompt.strip()
            else None
        )
        self._bare: bool = bool(self.config.get("bare"))
        self._permission_policy = self._initial_permission_policy()
        self._message_buffer: list[str] = []
        self._context_tokens = 0
        self._compact_tokens = (
            int(self.config.get("compact_tokens", DEFAULT_COMPACT_TOKENS))
            if self.provider is Provider.CLAUDE
            else 0
        )
        self._interrupt_timeout = float(
            self.config.get("interrupt_timeout", INTERRUPT_TIMEOUT_SECONDS)
        )
        self._stop_drain_timeout = float(self.config.get("stop_drain_timeout", 5.0))

    @property
    def identity(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "provider": str(self.provider),
            "provider_session_id": self._session_id,
            self._profile.session_id_key: self._session_id,
            "active_turn_id": self._active_turn_id,
            "pid": self._client.pid if self._client is not None else self._owned_pid,
            "process_start": self._process_start,
            "owner_uid": self._owner_uid,
            "pid_marker": self._pid_marker,
        }
        if self._fork_source_session_id is not None:
            result["fork_source_session_id"] = self._fork_source_session_id
        return result

    def _initial_permission_policy(self) -> str:
        if self.provider is Provider.CLAUDE:
            mode = str(self.config.get("permission_mode") or "bypassPermissions")
            return "allow" if mode == "bypassPermissions" else "deny"
        if self.provider is Provider.CODEX:
            return "allow" if _codex_initial_mode(self.config) == "agent-full-access" else "deny"
        return "allow"

    async def start(self, message: str) -> DeliveryAck:
        async with self._delivery_lock:
            return await self._start_turn(message)

    async def fork(
        self, source_session_id: str, *, send_system_prompt: bool = False
    ) -> dict[str, Any]:
        async with self._delivery_lock:
            try:
                client = await self._ensure_client()
                if not self._supports_fork:
                    raise ProviderError(
                        f"{self.provider} ACP server does not advertise session/fork support",
                        ambiguous=False,
                    )
                params: dict[str, Any] = {
                    "sessionId": source_session_id,
                    "cwd": str(self.workspace),
                    "mcpServers": [],
                    **self._session_extra_params(include_system_prompt=send_system_prompt),
                }
                fork_result = await client.request(
                    "session/fork",
                    params,
                    timeout=SESSION_SETUP_TIMEOUT_SECONDS,
                )
                returned_id = fork_result.get("sessionId")
                if not isinstance(returned_id, str) or not returned_id:
                    raise ProviderError(
                        "ACP session/fork did not return a sessionId", ambiguous=False
                    )
                if returned_id == source_session_id:
                    raise ProviderError(
                        f"ACP session/fork returned the source sessionId {source_session_id!r} "
                        "instead of a distinct forked session",
                        ambiguous=False,
                    )
                self._session_id = returned_id
                self._fork_source_session_id = source_session_id
                await self._emit(
                    "provider.session",
                    {
                        "provider_session_id": self._session_id,
                        self._profile.session_id_key: self._session_id,
                        "forked_from": source_session_id,
                    },
                    "session/fork",
                )
                await self._apply_session_config(client, self._session_id, fork_result)
                self._session_loaded = True
                return self.identity
            except ProviderError:
                raise
            except Exception as error:
                raise ProviderError(str(error), ambiguous=False) from error

    async def open_session(self) -> dict[str, Any]:
        """Open (or resume) the ACP session and apply this adapter's config."""
        async with self._delivery_lock:
            try:
                await self._ensure_session()
            except ProviderError:
                raise
            except Exception as error:
                raise ProviderError(str(error), ambiguous=False) from error
            return self.identity

    async def _start_turn(self, message: str) -> DeliveryAck:
        try:
            if self._turn_task is not None and not self._turn_task.done():
                await self.stop()
            client = await self._ensure_session()
            if self._session_id is None:
                raise ProviderError("ACP server did not return a sessionId", ambiguous=False)
            turn_id = str(uuid.uuid4())
            self._active_turn_id = turn_id
            self._message_buffer.clear()
            try:
                request_id, future = await client.send_request(
                    "session/prompt",
                    {
                        "sessionId": self._session_id,
                        "prompt": [{"type": "text", "text": message}],
                    },
                )
            except BaseException:
                if self._active_turn_id == turn_id:
                    self._active_turn_id = None
                raise
            self._turn_task = asyncio.create_task(
                self._watch_prompt(client, turn_id, request_id, future),
                name=f"acp-turn-{self.worker_id}",
            )
            detail = {"method": "session/prompt", "turn_id": turn_id}
            await self._emit("provider.delivery", detail, "session/prompt")
            return DeliveryAck(True, "new_turn", self.identity, detail)
        except ProviderError:
            raise
        except Exception as error:
            await self._emit("provider.delivery.failed", {"error": str(error)}, "session/prompt")
            raise ProviderError(str(error), ambiguous=False) from error

    async def steer(self, message: str) -> DeliveryAck:
        async with self._delivery_lock:
            if not self._profile.live_steer:
                raise ProviderError(f"{self.provider} workers cannot steer", ambiguous=False)
            if self._session_id is None or self._active_turn_id is None:
                raise ProviderError("no active turn", ambiguous=False)
            client = self._client
            if client is None or not client.running or not self._session_loaded:
                raise ProviderError("no live ACP client", ambiguous=False)
            if not self._supports_steering:
                raise ProviderError(
                    "ACP server does not advertise _session/steering", ambiguous=False
                )

            try:
                result = await client.request(
                    STEER_METHOD,
                    {
                        "sessionId": self._session_id,
                        "prompt": [{"type": "text", "text": message}],
                        "_meta": {"steering": {"idleBehavior": "promptRequired"}},
                    },
                    timeout=STEER_RPC_TIMEOUT_SECONDS,
                )
            except AcpResponseError as error:
                await self._emit("provider.delivery.failed", {"error": str(error)}, STEER_METHOD)
                raise ProviderError(str(error), ambiguous=False) from error
            except Exception as error:
                await self._emit("provider.delivery.failed", {"error": str(error)}, STEER_METHOD)
                raise ProviderError(str(error), ambiguous=True) from error

            outcome = result.get("outcome")
            if outcome == "injected":
                detail = {"method": STEER_METHOD, "outcome": "injected"}
                await self._emit("provider.delivery", detail, STEER_METHOD)
                return DeliveryAck(True, "active_turn_steer", self.identity, detail)
            if outcome == "startedNewTurn":
                raise ProviderError(
                    "ACP server started an untracked turn from _session/steering",
                    ambiguous=True,
                    detail={"outcome": outcome},
                )
            reason = str(result.get("reason") or outcome or "steer_rejected")
            raise ProviderError(
                f"steering refused ({reason})",
                ambiguous=False,
                detail={"reason": reason, "outcome": outcome},
            )

    async def interrupt(self) -> DeliveryAck:
        async with self._delivery_lock:
            if self._session_id is None or self._active_turn_id is None:
                return DeliveryAck(False, "failed", self.identity, {"reason": "no active turn"})
            if self._client is None or not self._client.running:
                return DeliveryAck(False, "failed", self.identity, {"reason": "no live ACP client"})
            turn_id = self._active_turn_id
            turn_task = self._turn_task
            try:
                await self._client.notify("session/cancel", {"sessionId": self._session_id})
                await self._emit(
                    "provider.interrupt.requested",
                    {"active_turn_id": turn_id},
                    "session/cancel",
                )
                if turn_task is not None and not turn_task.done():
                    await asyncio.wait_for(
                        asyncio.shield(turn_task), timeout=self._interrupt_timeout
                    )
            except TimeoutError:
                detail = {
                    "confirmed": False,
                    "active_turn_id": turn_id,
                    "error": f"session/cancel did not settle within {self._interrupt_timeout:.1f}s",
                }
                await self._emit("provider.delivery.failed", detail, "session/cancel")
                return DeliveryAck(False, "failed", self.identity, detail)
            except Exception as error:
                await self._emit(
                    "provider.delivery.failed", {"error": str(error)}, "session/cancel"
                )
                raise ProviderError(str(error), ambiguous=False) from error
            return DeliveryAck(
                True,
                "interrupted_replacement",
                self.identity,
                {"method": "session/cancel", "confirmed": True, "active_turn_id": turn_id},
            )

    async def stop(self) -> None:
        self._stopping = True
        client = self._client
        session_id = self._session_id
        turn_task = self._turn_task
        self._turn_task = None
        if client is not None and client.running and session_id is not None:
            if turn_task is not None and not turn_task.done():
                with contextlib.suppress(Exception):
                    await client.notify("session/cancel", {"sessionId": session_id})
                with contextlib.suppress(TimeoutError, Exception):
                    await asyncio.wait_for(asyncio.shield(turn_task), timeout=2.0)
            if self._supports_close:
                with contextlib.suppress(Exception):
                    await client.request(
                        "session/close",
                        {"sessionId": session_id},
                        timeout=SESSION_CLOSE_TIMEOUT_SECONDS,
                    )
        if turn_task is not None and not turn_task.done():
            await cancel_observer(turn_task)
        if self._events_task is not None:
            await cancel_observer(self._events_task)
            self._events_task = None
        if client is not None:
            await client.close(drain_timeout=self._stop_drain_timeout)
            self._client = None
        else:
            await self._terminate_persisted_orphan()
        self._session_loaded = False
        self._active_turn_id = None
        self._message_buffer.clear()

    async def close(self) -> None:
        await self.stop()

    async def alive(self) -> bool:
        if self._client is not None:
            return self._client.running
        owned = self._persisted_process()
        return owned is not None and is_owned_process(owned[0], self.worker_id, owned[1])

    async def reconcile(self) -> ReconcileResult:
        if self._client is not None:
            return ReconcileResult("running" if self._client.running else "gone", self.identity)
        terminated = await self._terminate_persisted_orphan()
        detail = {"owned_orphan_terminated": True} if terminated else {}
        return ReconcileResult("gone", self.identity, detail)

    def _system_prompt_params(self) -> dict[str, Any]:
        if self._system_prompt is None:
            return {}
        if not self._supports_system_prompt:
            raise ProviderError(
                f"{self.provider} ACP server does not advertise appended systemPrompt support",
                ambiguous=False,
            )
        if self.provider is Provider.AGY:
            return {"_meta": {"antigravity": {"systemPrompt": {"append": self._system_prompt}}}}
        return {
            "systemPrompt": {
                "mode": "append",
                "content": [{"type": "text", "text": self._system_prompt}],
            }
        }

    def _session_extra_params(self, *, include_system_prompt: bool = True) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if include_system_prompt:
            params.update(self._system_prompt_params())
        if self.provider is Provider.CLAUDE and self._bare:
            meta = dict(params.get("_meta") or {})
            claude_meta = dict(meta.get("claudeCode") or {})
            claude_opts = dict(claude_meta.get("options") or {})
            claude_opts.update(
                {
                    "settingSources": [],
                    "strictMcpConfig": True,
                    "mcpServers": {},
                    "extraArgs": {"disable-slash-commands": ""},
                    "tools": list(CLAUDE_BARE_TOOLS),
                }
            )
            claude_meta["options"] = claude_opts
            meta["claudeCode"] = claude_meta
            params["_meta"] = meta
        return params

    async def _ensure_session(self) -> AcpClient:
        client = await self._ensure_client()
        if self._session_loaded and self._session_id is not None:
            return client
        if self._session_id is not None:
            session_result = await self._open_existing_session(client, self._session_id)
        else:
            if self._fork_source_session_id is not None:
                raise ProviderError(
                    f"worker was created by fork from {self._fork_source_session_id!r} "
                    "without a forked sessionId; refusing to start a fresh session",
                    ambiguous=False,
                )
            session_result = await client.request(
                "session/new",
                {"cwd": str(self.workspace), "mcpServers": [], **self._session_extra_params()},
                timeout=SESSION_SETUP_TIMEOUT_SECONDS,
            )
            returned_id = session_result.get("sessionId")
            if not isinstance(returned_id, str) or not returned_id:
                raise ProviderError("ACP session/new did not return a sessionId", ambiguous=False)
            self._session_id = returned_id
            await self._emit(
                "provider.session",
                {
                    "provider_session_id": self._session_id,
                    self._profile.session_id_key: self._session_id,
                },
                "session/new",
            )
        await self._apply_session_config(client, self._session_id, session_result)
        self._session_loaded = True
        return client

    async def _open_existing_session(self, client: AcpClient, session_id: str) -> dict[str, Any]:
        params = {
            "sessionId": session_id,
            "cwd": str(self.workspace),
            "mcpServers": [],
            **self._session_extra_params(),
        }
        if self._supports_resume:
            return await client.request(
                "session/resume", params, timeout=SESSION_SETUP_TIMEOUT_SECONDS
            )
        if self._supports_load:
            self._suppressing_replay = True
            try:
                result = await client.request(
                    "session/load", params, timeout=SESSION_SETUP_TIMEOUT_SECONDS
                )
                await client.sync_events()
                return result
            finally:
                self._suppressing_replay = False
        raise ProviderError(
            f"{self.provider} ACP server does not support session/resume or session/load",
            ambiguous=False,
        )

    async def _set_config(
        self, client: AcpClient, session_id: str, config_id: str, value: str
    ) -> list[Any] | None:
        try:
            result = await client.request(
                "session/set_config_option",
                {"sessionId": session_id, "configId": config_id, "value": value},
                timeout=SESSION_SETUP_TIMEOUT_SECONDS,
            )
        except AcpResponseError as error:
            detail = error.message or str(error)
            raise ProviderError(
                f"failed to set {config_id}={value!r} on {self.provider}: {detail}",
                ambiguous=False,
            ) from error
        updated = result.get("configOptions")
        return updated if isinstance(updated, list) else None

    async def _apply_session_config(
        self, client: AcpClient, session_id: str, session_result: Mapping[str, Any]
    ) -> None:
        config_options = session_result.get("configOptions")
        modes_info = session_result.get("modes")

        if (desired_mode := self._desired_mode()) is not None:
            mode_opt = _find_config_option(config_options, categories=("mode",), ids=("mode",))
            if mode_opt is not None:
                if mode_opt.get("currentValue") != desired_mode and (
                    updated := await self._set_config(
                        client, session_id, str(mode_opt["id"]), desired_mode
                    )
                ):
                    config_options = updated
            elif (
                isinstance(modes_info, Mapping) and modes_info.get("currentModeId") != desired_mode
            ):
                await client.request(
                    "session/set_mode",
                    {"sessionId": session_id, "modeId": desired_mode},
                    timeout=SESSION_SETUP_TIMEOUT_SECONDS,
                )

        used_set_model = False
        if model := self.config.get("model"):
            model_str = str(model)
            model_opt = _find_config_option(config_options, categories=("model",), ids=("model",))
            option_values = _option_values(model_opt) if model_opt is not None else set()
            if model_opt is not None and (not option_values or model_str in option_values):
                if model_opt.get("currentValue") != model_str and (
                    updated := await self._set_config(
                        client, session_id, str(model_opt["id"]), model_str
                    )
                ):
                    config_options = updated
            elif model_str in _available_model_ids(session_result) or model_opt is None:
                try:
                    await client.request(
                        "session/set_model",
                        {"sessionId": session_id, "modelId": model_str},
                        timeout=SESSION_SETUP_TIMEOUT_SECONDS,
                    )
                except AcpResponseError as error:
                    detail = error.message or str(error)
                    raise ProviderError(
                        f"failed to set model={model_str!r} on {self.provider}: {detail}",
                        ambiguous=False,
                    ) from error
                used_set_model = True
            elif updated := await self._set_config(
                client, session_id, str(model_opt["id"]), model_str
            ):
                config_options = updated

        if effort := self.config.get("reasoning_effort"):
            effort_str = str(effort)
            effort_opt = _find_config_option(
                config_options,
                categories=("thought_level", "reasoning_effort"),
                ids=self._profile.effort_config_ids,
            )
            if effort_opt is None:
                model_label = self.config.get("model") or "current model"
                raise ProviderError(
                    f"failed to set reasoning_effort={effort_str!r} on {self.provider}: "
                    f"{model_label!r} does not advertise an effort option",
                    ambiguous=False,
                )
            if used_set_model or effort_opt.get("currentValue") != effort_str:
                await self._set_config(client, session_id, str(effort_opt["id"]), effort_str)

    def _desired_mode(self) -> str | None:
        if self.provider is Provider.CLAUDE:
            requested = str(self.config.get("permission_mode") or "bypassPermissions")
            # claude-agent-acp rejects "dontAsk"; "default" + client-side denial matches it.
            return "default" if requested == "dontAsk" else requested
        if self.provider is Provider.CODEX:
            return _codex_initial_mode(self.config)
        return None

    async def _ensure_client(self) -> AcpClient:
        if self._client is not None and self._client.running:
            return self._client
        if self._events_task is not None:
            await cancel_observer(self._events_task)
            self._events_task = None
        if self._client is not None:
            await self._client.close(drain_timeout=self._stop_drain_timeout)
            self._client = None
        self._session_loaded = False
        self._stopping = False
        if self.provider is Provider.AGY and self._bare:
            ensure_bare_agy_dir()
        command = resolve_acp_command(self.provider, self.config)
        env = build_acp_environment(self.provider, self.worker_id, self.config)
        self._client = await AcpClient.launch(
            command,
            cwd=self.workspace,
            env=env,
            request_handler=self._handle_server_request,
        )
        self._owned_pid = self._client.pid
        self._owner_uid = os.getuid()
        self._pid_marker = self.worker_id
        self._process_start = process_start(self._owned_pid)
        self._events_task = asyncio.create_task(
            self._forward_events(self._client),
            name=f"acp-events-{self.worker_id}",
        )
        try:
            init = await self._client.request(
                "initialize",
                {
                    "protocolVersion": ACP_PROTOCOL_VERSION,
                    "clientCapabilities": {},
                    "clientInfo": {"name": "daemond", "version": __version__},
                },
                timeout=INITIALIZE_TIMEOUT_SECONDS,
            )
        except BaseException:
            await self.stop()
            raise
        self._record_capabilities(init)
        await self._emit(
            "provider.started",
            {
                "provider": str(self.provider),
                "pid": self._client.pid,
                "resume": self._session_id is not None,
                "workspace": str(self.workspace),
                "agent_info": init.get("agentInfo"),
            },
            "acp/initialize",
        )
        return self._client

    def _record_capabilities(self, init_result: Mapping[str, Any]) -> None:
        caps = init_result.get("agentCapabilities")
        caps_map = caps if isinstance(caps, Mapping) else {}
        sess_caps = caps_map.get("sessionCapabilities")
        sess_map = sess_caps if isinstance(sess_caps, Mapping) else {}
        self._supports_load = bool(caps_map.get("loadSession") or caps_map.get("load_session"))
        self._supports_resume = sess_map.get("resume") not in (None, False)
        self._supports_close = sess_map.get("close") not in (None, False)
        self._supports_fork = sess_map.get("fork") not in (None, False)
        meta = init_result.get("_meta")
        steering = meta.get("steering") if isinstance(meta, Mapping) else None
        self._supports_steering = bool(
            isinstance(steering, Mapping) and steering.get("supported") is True
        )
        if self.provider is Provider.AGY:
            caps_meta = caps_map.get("_meta")
            antigravity_meta = (
                caps_meta.get("antigravity") if isinstance(caps_meta, Mapping) else None
            )
            agy_sp = (
                antigravity_meta.get("systemPrompt")
                if isinstance(antigravity_meta, Mapping)
                else None
            )
            self._supports_system_prompt = bool(
                isinstance(agy_sp, Mapping) and agy_sp.get("append") is True
            )
        else:
            self._supports_system_prompt = sess_map.get("systemPrompt") not in (None, False)

    async def _handle_server_request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method != "session/request_permission":
            raise NotImplementedError(method)
        options = params.get("options")
        option_list = (
            [o for o in options if isinstance(o, Mapping)] if isinstance(options, list) else []
        )
        preferred_kinds = (
            ("allow_always", "allow_once")
            if self._permission_policy == "allow"
            else ("reject_once", "reject_always")
        )
        for preferred in preferred_kinds:
            for option in option_list:
                if option.get("kind") == preferred and isinstance(option.get("optionId"), str):
                    return {"outcome": {"outcome": "selected", "optionId": option["optionId"]}}
        return {"outcome": {"outcome": "cancelled"}}

    async def _watch_prompt(
        self,
        client: AcpClient,
        turn_id: str,
        request_id: int,
        future: asyncio.Future[dict[str, Any]],
    ) -> None:
        try:
            result = await client.await_response("session/prompt", request_id, future)
        except asyncio.CancelledError:
            raise
        except AcpResponseError as error:
            if self._stopping:
                return
            await client.sync_events()
            await self._flush_message_buffer(turn_id)
            if self._active_turn_id == turn_id:
                self._active_turn_id = None
            await self._emit(
                "turn.failed",
                {
                    "turn_id": turn_id,
                    "session_id": self._session_id,
                    "error": {
                        "code": error.code,
                        "message": error.message or str(error),
                        **({"data": error.data} if error.data is not None else {}),
                    },
                },
                "session/prompt",
            )
            return
        except Exception as error:
            if self._stopping:
                return
            await client.sync_events()
            if self._stopping:
                return
            await self._flush_message_buffer(turn_id)
            if self._active_turn_id == turn_id:
                self._active_turn_id = None
            await self._emit(
                "provider.connection.failed",
                {"turn_id": turn_id, "error": str(error)},
                "acp/eof",
            )
            return

        stop_reason = str(result.get("stopReason") or "end_turn")
        usage = result.get("usage")
        if not self._stopping:
            await client.sync_events()
        if not self._stopping:
            await self._flush_message_buffer(turn_id)
        if isinstance(usage, Mapping) and usage:
            await self._emit(
                "provider.usage",
                {
                    "turn_id": turn_id,
                    "session_id": self._session_id,
                    "stop_reason": stop_reason,
                    "usage": dict(usage),
                },
                "acp/turn_usage",
            )
        if self._stopping:
            return

        if stop_reason == "cancelled":
            if self._active_turn_id == turn_id:
                self._active_turn_id = None
            await self._emit(
                "turn.interrupted",
                {"turn_id": turn_id, "session_id": self._session_id, "stop_reason": stop_reason},
                "session/prompt",
            )
            return

        if stop_reason == "refusal":
            if self._active_turn_id == turn_id:
                self._active_turn_id = None
            await self._emit(
                "turn.failed",
                {
                    "turn_id": turn_id,
                    "session_id": self._session_id,
                    "stop_reason": stop_reason,
                    "error": {"message": "model refused the request"},
                },
                "session/prompt",
            )
            return

        if self._should_compact() and not self._stopping:
            compact_stop = await self._run_compaction(client, turn_id)
            if compact_stop == "cancelled":
                if self._stopping:
                    return
                if self._active_turn_id == turn_id:
                    self._active_turn_id = None
                await self._emit(
                    "turn.interrupted",
                    {
                        "turn_id": turn_id,
                        "session_id": self._session_id,
                        "stop_reason": "cancelled",
                    },
                    "compact/cancelled",
                )
                return

        if self._stopping:
            return
        if self._active_turn_id == turn_id:
            self._active_turn_id = None
        await self._emit(
            "turn.completed",
            {"turn_id": turn_id, "session_id": self._session_id, "stop_reason": stop_reason},
            "session/prompt",
        )

    def _should_compact(self) -> bool:
        return (
            self.provider is Provider.CLAUDE
            and self._compact_tokens > 0
            and self._context_tokens >= self._compact_tokens
            and self._session_id is not None
        )

    async def _run_compaction(self, client: AcpClient, turn_id: str) -> str:
        if self._session_id is None:
            raise RuntimeError("cannot compact ACP adapter without an active session")
        detail: dict[str, Any] = {
            "turn_id": turn_id,
            "context_tokens": self._context_tokens,
            "compact_tokens": self._compact_tokens,
        }
        await self._emit("provider.compact.started", detail, "compact/start")
        self._suppressing_replay = True
        self._compacting = True
        self._saw_compact_usage = False
        try:
            result = await client.request(
                "session/prompt",
                {
                    "sessionId": self._session_id,
                    "prompt": [{"type": "text", "text": "/compact"}],
                },
                timeout=COMPACT_TIMEOUT_SECONDS,
            )
            await client.sync_events()
            stop_reason = str(result.get("stopReason") or "end_turn")
            if stop_reason in {"cancelled", "refusal"}:
                if not self._stopping:
                    await self._emit(
                        "provider.compact.finished",
                        {"turn_id": turn_id, "outcome": stop_reason},
                        "compact/finish",
                    )
                return stop_reason
            if not self._saw_compact_usage:
                self._context_tokens = 0
            if not self._stopping:
                await self._emit(
                    "provider.compact.finished",
                    {"turn_id": turn_id, "outcome": "compacted"},
                    "compact/finish",
                )
            return stop_reason
        except Exception as error:
            if not self._stopping:
                await self._emit(
                    "provider.diagnostic",
                    {**detail, "message": f"/compact failed over ACP: {error}"},
                    "compact/failed",
                )
            return "failed"
        finally:
            self._message_buffer.clear()
            self._suppressing_replay = False
            self._compacting = False

    async def _forward_events(self, client: AcpClient) -> None:
        try:
            async for message in client.iter_events():
                method = str(message.get("method", "unknown"))
                params = message.get("params")
                if method in {"daemond/acpStderr", "daemond/acpStdoutDiagnostic"}:
                    text = params.get("text") if isinstance(params, Mapping) else None
                    if isinstance(text, str) and text.strip():
                        source = "acp/stderr" if method == "daemond/acpStderr" else "acp/stdout"
                        await self._emit("provider.raw", {"message": text}, source)
                elif method == "session/update" and isinstance(params, Mapping):
                    await self._handle_session_update(params)
                elif method == "session/request_permission" and isinstance(params, Mapping):
                    await self._emit(
                        "provider.raw",
                        {"policy": self._permission_policy, "toolCall": params.get("toolCall")},
                        method,
                    )
                else:
                    await self._emit("provider.raw", message, method)
        except asyncio.CancelledError:
            raise
        except AcpProtocolError as error:
            turn_watching = self._turn_task is not None and not self._turn_task.done()
            if not self._stopping and self._active_turn_id is not None and not turn_watching:
                turn_id, self._active_turn_id = self._active_turn_id, None
                await self._emit(
                    "provider.connection.failed",
                    {"turn_id": turn_id, "error": str(error)},
                    "acp/eof",
                )
        except Exception as error:
            await self._emit(
                "provider.failure",
                {"turn_id": self._active_turn_id, "error": str(error)},
                "acp/observer-failed",
            )

    async def _handle_session_update(self, params: Mapping[str, Any]) -> None:
        if self._stopping:
            return
        session_id = params.get("sessionId")
        if (
            self._session_id is not None
            and isinstance(session_id, str)
            and session_id != self._session_id
        ):
            return
        update = params.get("update")
        if not isinstance(update, Mapping):
            return
        update_type = str(update.get("sessionUpdate") or update.get("type") or "unknown")
        if self._suppressing_replay and not (self._compacting and update_type == "usage_update"):
            return
        if update_type == "agent_message_chunk":
            content = update.get("content")
            if isinstance(content, Mapping) and content.get("type") == "text":
                text = content.get("text")
                if isinstance(text, str) and text:
                    self._message_buffer.append(text)
            return
        if update_type == "agent_thought_chunk":
            if self._message_buffer:
                await self._flush_message_buffer(self._active_turn_id)
            return
        if update_type == "tool_call":
            await self._flush_message_buffer(self._active_turn_id)
            await self._emit(
                "provider.raw",
                {**_compact_update(update), "turn_id": self._active_turn_id},
                f"acp/{update_type}",
            )
            return
        if update_type == "usage_update":
            used = update.get("used")
            if isinstance(used, int) and not isinstance(used, bool) and used >= 0:
                self._context_tokens = used
                if self._compacting:
                    self._saw_compact_usage = True
            await self._emit(
                "provider.raw",
                {**_compact_update(update), "turn_id": self._active_turn_id},
                "acp/usage_update",
            )
            return
        if update_type in {
            "tool_call_update",
            "plan",
            "current_mode_update",
            "config_option_update",
            "session_info_update",
        }:
            await self._emit(
                "provider.raw",
                {**_compact_update(update), "turn_id": self._active_turn_id},
                f"acp/{update_type}",
            )

    async def _flush_message_buffer(self, turn_id: str | None) -> None:
        if not self._message_buffer:
            return
        text = "".join(self._message_buffer).strip()
        self._message_buffer.clear()
        if not text:
            return
        await self._emit(
            "assistant.message",
            {"turn_id": turn_id, "session_id": self._session_id, "text": text},
            "acp/agent_message",
        )

    async def _emit(self, kind: str, payload: dict[str, Any], provider_event: str) -> None:
        await self._event_sink(ProviderEvent(kind, payload, provider_event))

    async def _terminate_persisted_orphan(self) -> bool:
        owned = self._persisted_process()
        if owned is None:
            return False
        pid, started_at = owned
        return await terminate_owned_process(pid, self.worker_id, started_at)

    def _persisted_process(self) -> tuple[int, str] | None:
        if (
            self._owned_pid is None
            or self._process_start is None
            or self._owner_uid != os.getuid()
            or self._pid_marker != self.worker_id
        ):
            return None
        return self._owned_pid, self._process_start
