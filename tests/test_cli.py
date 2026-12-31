from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest

import daemond
import daemond.cli as cli_module


def test_package_version_matches_distribution_metadata() -> None:
    assert daemond.__version__ == version("daemond")


def test_version_flag_prints_distribution_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli_module.main(["--version"])

    assert caught.value.code == 0
    assert capsys.readouterr().out == f"{version('daemond')}\n"


@pytest.mark.asyncio
async def test_codex_spawn_sends_launcher_to_resident_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            assert state_dir == tmp_path

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    monkeypatch.setenv("DAEMOND_CODEX_ACP_BIN", "/tools/codex-acp")
    args = cli_module.build_parser().parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "spawn",
            "--name",
            "worker-1",
            "--provider",
            "codex",
            "prompt",
        ]
    )

    await cli_module._run(args)

    assert requests[0][1]["config"]["acp_command"] == ["/tools/codex-acp"]


@pytest.mark.asyncio
async def test_claude_spawn_does_not_use_codex_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs: list[dict[str, Any]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            del operation
            configs.append(params["config"])
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    args = cli_module.build_parser().parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "spawn",
            "--name",
            "worker-1",
            "--provider",
            "claude",
            "prompt",
        ]
    )

    await cli_module._run(args)

    assert "codex_path" not in configs[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "flag", "expected"),
    [("claude", True, True), ("claude", False, False), ("codex", False, False)],
)
async def test_spawn_includes_trust_workspace_only_when_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    flag: bool,
    expected: bool,
) -> None:
    configs: list[dict[str, Any]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            del operation
            configs.append(params["config"])
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    command = ["--state-dir", str(tmp_path), "spawn", "--name", "w", "--provider", provider]
    if flag:
        command.append("--trust-workspace")
    command.append("prompt")

    await cli_module._run(cli_module.build_parser().parse_args(command))

    assert ("trust_workspace" in configs[0]) is expected
    if expected:
        assert configs[0]["trust_workspace"] is True


@pytest.mark.parametrize(
    ("delivery_result", "expect_exit"),
    [("failed", True), ("ambiguous", False), ("delivered", False)],
)
def test_only_a_definite_delivery_failure_exits_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delivery_result: str,
    expect_exit: bool,
) -> None:
    class StubClient:
        def __init__(self, state_dir: Path) -> None:
            self.state_dir = state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            return {
                "worker": {"id": "w1", "state": "interrupted"},
                "message": {
                    "id": "m1",
                    "result": delivery_result,
                    "error": {"code": "launch_failed", "message": "File name too long"},
                },
            }

    monkeypatch.setattr(cli_module, "Client", StubClient)
    argv = [
        "--state-dir",
        str(tmp_path),
        "spawn",
        "--name",
        "worker-1",
        "--provider",
        "claude",
        "prompt",
    ]

    if not expect_exit:
        assert cli_module.main(argv) == 0
        return
    with pytest.raises(SystemExit) as caught:
        cli_module.main(argv)
    assert caught.value.code == 1


@pytest.mark.asyncio
async def test_codex_spawn_forwards_reasoning_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs: list[dict[str, Any]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            del operation
            configs.append(params["config"])
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    args = cli_module.build_parser().parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "spawn",
            "--name",
            "worker-1",
            "--provider",
            "codex",
            "--reasoning-effort",
            "xhigh",
            "prompt",
        ]
    )

    await cli_module._run(args)

    assert configs[0]["reasoning_effort"] == "xhigh"


@pytest.mark.asyncio
async def test_spawn_without_reasoning_effort_omits_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs: list[dict[str, Any]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            del operation
            configs.append(params["config"])
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    args = cli_module.build_parser().parse_args(
        ["--state-dir", str(tmp_path), "spawn", "--name", "w", "--provider", "codex", "prompt"]
    )

    await cli_module._run(args)

    assert "reasoning_effort" not in configs[0]


@pytest.mark.asyncio
async def test_claude_spawn_forwards_reasoning_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs: list[dict[str, Any]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            del operation
            configs.append(params["config"])
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    args = cli_module.build_parser().parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "spawn",
            "--name",
            "worker-1",
            "--provider",
            "claude",
            "--reasoning-effort",
            "max",
            "prompt",
        ]
    )

    await cli_module._run(args)

    assert configs[0]["reasoning_effort"] == "max"


@pytest.mark.asyncio
async def test_effort_outside_the_provider_range_fails_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RefusingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("spawn must not reach the daemon")

    monkeypatch.setattr(cli_module, "Client", RefusingClient)

    for provider, effort in (("codex", "max"), ("claude", "minimal")):
        args = cli_module.build_parser().parse_args(
            [
                "--state-dir",
                str(tmp_path),
                "spawn",
                "--name",
                "worker-1",
                "--provider",
                provider,
                "--reasoning-effort",
                effort,
                "prompt",
            ]
        )
        with pytest.raises(ValueError, match="invalid reasoning_effort"):
            await cli_module._run(args)


def test_invalid_reasoning_effort_is_rejected_by_the_parser(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as caught:
        cli_module.build_parser().parse_args(
            [
                "--state-dir",
                str(tmp_path),
                "spawn",
                "--name",
                "worker-1",
                "--provider",
                "codex",
                "--reasoning-effort",
                "extreme",
            ]
        )
    assert caught.value.code == 2


def test_spawn_help_documents_reasoning_effort() -> None:
    _, subparsers = cli_module._build_parsers()
    help_text = subparsers["spawn"].format_help()

    assert "--reasoning-effort" in help_text
    assert "xhigh" in help_text
    assert "max" in help_text


@pytest.mark.asyncio
async def test_spawn_forwards_the_attribution_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    args = cli_module.build_parser().parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "spawn",
            "--name",
            "worker-1",
            "--provider",
            "claude",
            "--tag",
            "team-alpha",
            "prompt",
        ]
    )

    await cli_module._run(args)

    assert requests[0][1]["attribution_tag"] == "team-alpha"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("environment", "expected_id", "expected_kind"),
    [
        ({"CLAUDE_CODE_SESSION_ID": "claude-1"}, "claude-1", "claude_session_id"),
        ({"CODEX_THREAD_ID": "codex-1"}, "codex-1", "codex_thread_id"),
        ({}, None, None),
    ],
)
async def test_spawn_reports_the_dispatching_session_from_its_own_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
    expected_id: str | None,
    expected_kind: str | None,
) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    for variable in ("CLAUDE_CODE_SESSION_ID", "CODEX_THREAD_ID"):
        monkeypatch.delenv(variable, raising=False)
    for variable, value in environment.items():
        monkeypatch.setenv(variable, value)
    args = cli_module.build_parser().parse_args(
        ["--state-dir", str(tmp_path), "spawn", "--name", "worker-1", "--provider", "claude"]
    )

    await cli_module._run(args)

    assert requests[0][1]["dispatcher_session_id"] == expected_id
    assert requests[0][1]["dispatcher_session_kind"] == expected_kind


@pytest.mark.asyncio
async def test_history_requests_a_page_of_one_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    args = cli_module.build_parser().parse_args(
        ["--state-dir", str(tmp_path), "history", "worker-1", "--after", "12"]
    )

    await cli_module._run(args)

    assert requests == [
        ("history", {"reference": "worker-1", "after": 12, "limit": 200}),
    ]


@pytest.mark.asyncio
async def test_status_forwards_state_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    args = cli_module.build_parser().parse_args(
        ["--state-dir", str(tmp_path), "status", "--state", "running"]
    )

    await cli_module._run(args)

    assert requests == [("status", {"reference": None, "state": "running"})]


def test_status_rejects_unknown_state(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as caught:
        cli_module.build_parser().parse_args(
            ["--state-dir", str(tmp_path), "status", "--state", "unknown"]
        )

    assert caught.value.code == 2


@pytest.mark.asyncio
async def test_arm_parses_command_and_resolves_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            assert state_dir == tmp_path

        async def request(
            self, operation: str, params: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            requests.append((operation, params or {}))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    monkeypatch.setenv("PATH", "/opt/caller/bin:/usr/bin")
    monkeypatch.setattr(
        cli_module.shutil, "which", lambda c, path=None: "/bin/echo" if c == "echo" else None
    )
    resolved_echo = str(Path("/bin").resolve() / "echo")
    cases = [
        (["worker", "--deadline", "2h", "--", "echo", "hello"], 7200.0, ["/bin/echo", "hello"]),
        (["--deadline=2h", "worker", "--", "echo", "hello"], 7200.0, ["/bin/echo", "hello"]),
        (["worker", "--deadline", "3m", "--", "echo"], 180.0, ["/bin/echo"]),
        (["worker", "--", "echo", "--deadline", "x"], 7200.0, ["/bin/echo", "--deadline", "x"]),
    ]
    for tail, deadline, command in cases:
        args = cli_module.parse_args(["--state-dir", str(tmp_path), "arm", *tail])
        await cli_module._run(args)
        assert requests[-1] == (
            "arm",
            {
                "reference": "worker",
                "argv": [resolved_echo, *command[1:]],
                "cwd": str(Path.cwd()),
                "deadline": deadline,
                "path": "/opt/caller/bin:/usr/bin",
            },
        )
    bad = cli_module.parse_args(["--state-dir", str(tmp_path), "arm", "worker", "--", "missing"])
    with pytest.raises(ValueError, match="command not found"):
        await cli_module._run(bad)


def test_arm_help_documents_command_separator_and_list_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as caught:
        cli_module.parse_args(["arm", "--help"])
    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    assert "-- <cmd> [args...]" in help_text
    assert "--list" in help_text
    assert "--all" in help_text
    assert "--limit" in help_text
    assert "--cancel" in help_text
    assert "--deadline" in help_text


@pytest.mark.asyncio
async def test_arm_list_forwards_all_and_limit_and_validates_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, dict[str, Any] | None]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            assert state_dir == tmp_path

        async def request(
            self, operation: str, params: dict[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            requests.append((operation, params))
            return []

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    cases: list[tuple[list[str], tuple[str, dict[str, Any] | None]]] = [
        (["--list"], ("arms", None)),
        (["--list", "--all"], ("arms", {"include_all": True})),
        (["--list", "--limit", "5"], ("arms", {"limit": 5})),
        (["--list", "--all", "--limit", "25"], ("arms", {"include_all": True, "limit": 25})),
    ]
    for tail, expected in cases:
        args = cli_module.parse_args(["--state-dir", str(tmp_path), "arm", *tail])
        await cli_module._run(args)
        assert requests[-1] == expected

    invalid_cases = [
        (["--all"], "--all and --limit require --list"),
        (["--limit", "5"], "--all and --limit require --list"),
        (["--list", "--limit", "0"], "--limit must be positive"),
        (["--list", "--limit", "-2"], "--limit must be positive"),
        (["--list", "--", "echo"], "does not take a worker or command"),
        (["--list", "--"], "does not take a worker or command"),
        (["--cancel", "worker", "--"], "takes only a worker name"),
        (["worker"], "usage: daemond arm"),
    ]
    for tail, pattern in invalid_cases:
        args = cli_module.parse_args(["--state-dir", str(tmp_path), "arm", *tail])
        with pytest.raises(ValueError, match=pattern):
            await cli_module._run(args)


def test_spawn_help_documents_arm_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli_module.parse_args(["spawn", "--help"])
    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    assert "--arm <cmd> [args...]" in help_text
    assert "--arm-deadline" in help_text


@pytest.mark.asyncio
async def test_spawn_arm_parses_command_and_preserves_prompt_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            assert state_dir == tmp_path

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    monkeypatch.setenv("PATH", "/opt/caller/bin:/usr/bin")
    monkeypatch.setattr(
        cli_module.shutil, "which", lambda c, path=None: "/bin/echo" if c == "echo" else None
    )
    base = ["--state-dir", str(tmp_path), "spawn", "--name", "worker-1", "--provider", "codex"]

    arm_cases = [
        (
            ["Fix bug", "--arm", "echo", "hello"],
            "Fix bug",
            7200.0,
            ["/bin/echo", "hello"],
        ),
        (
            [
                "--arm-deadline",
                "30m",
                "Fix bug",
                "--arm",
                "echo",
                "--name",
                "x",
                "--help",
                "--",
                "y",
            ],
            "Fix bug",
            1800.0,
            ["/bin/echo", "--name", "x", "--help", "--", "y"],
        ),
        (
            ["Fix bug", "--arm", "--", "echo", "--flag"],
            "Fix bug",
            7200.0,
            ["/bin/echo", "--flag"],
        ),
        (
            ["Fix bug", "--arm=echo", "hello"],
            "Fix bug",
            7200.0,
            ["/bin/echo", "hello"],
        ),
        (
            ["--arm", "echo", "idle"],
            None,
            7200.0,
            ["/bin/echo", "idle"],
        ),
        (
            ["--", "--arm", "--arm", "echo", "dash-prompt"],
            "--arm",
            7200.0,
            ["/bin/echo", "dash-prompt"],
        ),
        (
            ["--arm-deadline", "5m", "--", "--help", "--arm", "echo", "--help"],
            "--help",
            300.0,
            ["/bin/echo", "--help"],
        ),
    ]
    resolved_echo = str(Path("/bin").resolve() / "echo")
    for tail, expected_prompt, expected_deadline, expected_argv in arm_cases:
        args = cli_module.parse_args([*base, *tail])
        await cli_module._run(args)
        operation, params = requests[-1]
        assert operation == "spawn"
        assert params["prompt"] == expected_prompt
        assert params["arm"] == {
            "argv": [resolved_echo, *expected_argv[1:]],
            "cwd": str(Path.cwd()),
            "deadline": expected_deadline,
            "path": "/opt/caller/bin:/usr/bin",
        }

    # Without --arm: dash-prefixed prompts and option values equal to "--arm" stay intact.
    plain_cases = [
        (["--", "- Fix bug"], "- Fix bug", None),
        (["--", "--arm"], "--arm", None),
        (["--tag=--arm", "Fix bug"], "Fix bug", "--arm"),
    ]
    for tail, expected_prompt, expected_tag in plain_cases:
        args = cli_module.parse_args([*base, *tail])
        await cli_module._run(args)
        _, params = requests[-1]
        assert params["prompt"] == expected_prompt
        assert params["attribution_tag"] == expected_tag
        assert "arm" not in params

    # Missing value before --arm stays an argparse error rather than running "Fix bug" as an arm.
    with pytest.raises(SystemExit) as caught:
        cli_module.parse_args([*base, "--tag", "--arm", "Fix bug"])
    assert caught.value.code == 2


@pytest.mark.asyncio
async def test_spawn_arm_rejects_invalid_usage_before_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RefusingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("spawn must not reach the daemon")

    monkeypatch.setattr(cli_module, "Client", RefusingClient)
    monkeypatch.setattr(
        cli_module.shutil, "which", lambda c, path=None: "/bin/echo" if c == "echo" else None
    )
    base = ["--state-dir", str(tmp_path), "spawn", "--name", "worker-1", "--provider", "codex"]

    bad_cases = [
        (["--arm-deadline", "10m", "Fix bug"], "--arm-deadline requires --arm"),
        (["Fix bug", "--arm"], "usage: daemond spawn"),
        (["Fix bug", "--arm", "--"], "usage: daemond spawn"),
        (["Fix bug", "--arm="], "usage: daemond spawn"),
        (["Fix bug", "--arm", "missing-cmd"], "arm command not found"),
        (["--arm-deadline", "0", "Fix bug", "--arm", "echo"], "positive and finite"),
        (["--arm-deadline=-5s", "Fix bug", "--arm", "echo"], "positive and finite"),
    ]
    for tail, pattern in bad_cases:
        args = cli_module.parse_args([*base, *tail])
        with pytest.raises(ValueError, match=pattern):
            await cli_module._run(args)


@pytest.mark.parametrize("command", ["spawn", "send"])
@pytest.mark.parametrize("stdin", ["", "  \n\t"])
def test_empty_stdin_rejected_before_request(command, stdin, tmp_path, monkeypatch, capsys):
    import io
    import json

    class RecordingClient:
        def __init__(self, state_dir):
            pass

        async def request(self, *args):
            raise AssertionError("empty stdin must not reach daemon")

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    args = (
        ["spawn", "--name", "w", "--provider", "codex", "-"]
        if command == "spawn"
        else ["send", "w", "-"]
    )
    with pytest.raises(SystemExit):
        cli_module.main(["--state-dir", str(tmp_path), *args])
    output = json.loads(capsys.readouterr().err)
    assert "stdin" in str(output)


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["spawn", "send"])
async def test_stdin_forwarded_verbatim(command, tmp_path, monkeypatch):
    import io

    requests = []

    class RecordingClient:
        def __init__(self, state_dir):
            pass

        async def request(self, operation, params):
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    monkeypatch.setattr("sys.stdin", io.StringIO("  hello\nworld\n"))
    args = (
        ["spawn", "--name", "w", "--provider", "codex", "-"]
        if command == "spawn"
        else ["send", "w", "-"]
    )
    await cli_module._run(cli_module.parse_args(["--state-dir", str(tmp_path), *args]))
    assert requests[0][1]["prompt" if command == "spawn" else "body"] == "  hello\nworld\n"


@pytest.mark.parametrize("command", ["spawn", "send"])
def test_stdin_documented_in_help(command, capsys):
    with pytest.raises(SystemExit):
        cli_module.parse_args([command, "--help"])
    assert "- to read stdin" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_status_flags_forwarded(tmp_path, monkeypatch):
    requests = []

    class RecordingClient:
        def __init__(self, state_dir):
            pass

        async def request(self, operation, params):
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    await cli_module._run(cli_module.parse_args(["status", "--all", "--limit", "4"]))
    assert requests == [
        ("status", {"reference": None, "state": None, "include_all": True, "limit": 4})
    ]


def test_status_json_output_retains_rows_and_summary(monkeypatch, capsys):
    import json

    class RecordingClient:
        def __init__(self, state_dir):
            pass

        async def request(self, operation, params):
            return {
                "workers": [{"name": "active", "state": "idle"}],
                "omitted_terminal": {"stopped": 2},
            }

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    assert cli_module.main(["status"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["workers"] == [{"name": "active", "state": "idle"}]
    assert result["omitted_terminal"] == {"stopped": 2}


def _cli_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    last: list[dict[str, Any]] = []

    class _Client:
        def __init__(self, state_dir: Path) -> None: ...
        async def request(self, op: str, params: dict[str, Any]) -> dict[str, Any]:
            last.append(params)
            return {}

    monkeypatch.setattr(cli_module, "Client", _Client)
    for var in ("DAEMOND_CLAUDE_ACP_BIN", "DAEMOND_CODEX_ACP_BIN", "DAEMOND_AGY_BIN"):
        monkeypatch.delenv(var, raising=False)

    async def run(*argv: str) -> dict[str, Any]:
        await cli_module._run(cli_module.parse_args(["--state-dir", str(tmp_path), *argv]))
        return last[-1]

    return run


@pytest.mark.asyncio
async def test_spawn_and_arm_capture_path_and_resolve_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    durable_bin, shim = tmp_path / "fnm" / "bin", tmp_path / "fnm" / "shim.js"
    durable_bin.mkdir(parents=True)
    for target in (durable_bin / "node", shim):
        target.write_text("#!/bin/sh\n")
        target.chmod(0o755)
    for name in ("claude", "claude-agent-acp", "codex", "codex-acp", "agy", "wake"):
        (durable_bin / name).symlink_to(Path("..") / "shim.js")
    (tmp_path / "ms").symlink_to(tmp_path / "fnm")
    ephemeral_bin, run = tmp_path / "ms" / "bin", _cli_runner(tmp_path, monkeypatch)
    monkeypatch.setenv("PATH", f"{ephemeral_bin}:/usr/bin")
    expected_path = f"{ephemeral_bin}:{durable_bin}:/usr/bin"
    for prov, key, acp, extra in (
        ("claude", "claude_path", "claude-agent-acp", ["--arm", "wake"]),
        ("codex", "codex_path", "codex-acp", []),
        ("agy", "agy_path", "agy", []),
    ):
        p = await run("spawn", "--name", prov, "--provider", prov, "p", *extra)
        cfg = p["config"]
        assert cfg["path"] == expected_path
        assert cfg[key] == str(durable_bin / prov)
        assert cfg["acp_command"][0] == str(durable_bin / acp)
        if extra:
            assert p["arm"]["path"] == expected_path
            assert p["arm"]["argv"] == [str(durable_bin / "wake")]
    arm = await run("arm", "claude", "--", "wake", "--flag")
    assert arm["path"] == expected_path
    assert arm["argv"] == [str(durable_bin / "wake"), "--flag"]


@pytest.mark.asyncio
async def test_spawn_keeps_bare_acp_command_when_not_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "empty").mkdir()
    (tmp_path / "agy").write_text("#!/bin/sh\n")
    (tmp_path / "agy").chmod(0o755)
    run = _cli_runner(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    cfg = (await run("spawn", "--name", "a", "--provider", "agy", "p"))["config"]
    assert cfg["agy_path"] == "agy"
    assert cfg["acp_command"][0] == "agy"


@pytest.mark.asyncio
async def test_spawn_system_prompt_inline_and_file_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _cli_runner(tmp_path, monkeypatch)
    caller_dir = tmp_path / "caller"
    worker_dir = tmp_path / "worker"
    home_dir = tmp_path / "home"
    caller_dir.mkdir()
    worker_dir.mkdir()
    home_dir.mkdir()

    # Inline preserves whitespace verbatim
    p = await run(
        "spawn",
        "--name",
        "w-inline",
        "--provider",
        "claude",
        "--cwd",
        str(worker_dir),
        "--system-prompt",
        "  Role: reviewer\nLine 2  ",
        "hello",
    )
    assert p["config"]["system_prompt"] == "  Role: reviewer\nLine 2  "

    # Relative --system-prompt-file resolves against caller CWD, not --cwd
    (caller_dir / "role.txt").write_text("From caller cwd\n", encoding="utf-8")
    (worker_dir / "role.txt").write_text("Wrong worker dir\n", encoding="utf-8")
    monkeypatch.chdir(caller_dir)
    p2 = await run(
        "spawn",
        "--name",
        "w-file",
        "--provider",
        "codex",
        "--cwd",
        str(worker_dir),
        "--system-prompt-file",
        "role.txt",
        "hello",
    )
    assert p2["config"]["system_prompt"] == "From caller cwd\n"

    # Supports ~ expansion
    monkeypatch.setenv("HOME", str(home_dir))
    (home_dir / "prompt.md").write_text("From home tilde\n", encoding="utf-8")
    p3 = await run(
        "spawn",
        "--name",
        "w-home",
        "--provider",
        "agy",
        "--cwd",
        str(worker_dir),
        "--system-prompt-file",
        "~/prompt.md",
        "hello",
    )
    assert p3["config"]["system_prompt"] == "From home tilde\n"

    # Omitting both omits system_prompt from config
    p4 = await run("spawn", "--name", "w-none", "--provider", "claude", "hello")
    assert "system_prompt" not in p4["config"]


@pytest.mark.asyncio
async def test_spawn_system_prompt_stdin_and_arm_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    run = _cli_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli_module.shutil, "which", lambda c, path=None: "/bin/echo" if c == "echo" else None
    )

    for flag in ("--system-prompt", "--system-prompt-file"):
        monkeypatch.setattr("sys.stdin", io.StringIO("  from stdin\n"))
        p = await run("spawn", "--name", "w", "--provider", "claude", flag, "-", "hi")
        assert p["config"]["system_prompt"] == "  from stdin\n"
        assert p["prompt"] == "hi"

    # Works cleanly alongside --arm, including --system-prompt=--arm
    p_arm = await run(
        "spawn",
        "--name",
        "w-arm",
        "--provider",
        "codex",
        "--system-prompt",
        "Role prompt",
        "hi",
        "--arm",
        "echo",
        "done",
    )
    assert p_arm["config"]["system_prompt"] == "Role prompt"
    assert p_arm["arm"]["argv"][-1] == "done"

    p_arm_eq = await run(
        "spawn",
        "--name",
        "w-arm-eq",
        "--provider",
        "codex",
        "--system-prompt=--arm",
        "hi",
        "--arm",
        "echo",
        "done",
    )
    assert p_arm_eq["config"]["system_prompt"] == "--arm"
    assert p_arm_eq["arm"]["argv"][-1] == "done"


@pytest.mark.asyncio
async def test_spawn_system_prompt_validation_rejects_invalid_inputs_before_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    class RefusingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("invalid system prompt must not reach the daemon")

    monkeypatch.setattr(cli_module, "Client", RefusingClient)
    base = ["--state-dir", str(tmp_path), "spawn", "--name", "w", "--provider", "claude"]

    # Mutually exclusive flags -> argparse error (exit 2)
    with pytest.raises(SystemExit) as caught:
        cli_module.parse_args(
            [*base, "--system-prompt", "a", "--system-prompt-file", "b.txt", "hi"]
        )
    assert caught.value.code == 2

    # Empty / whitespace-only inline text
    for bad_text in ("", "   \n\t "):
        args = cli_module.parse_args([*base, "--system-prompt", bad_text, "hi"])
        with pytest.raises(ValueError, match="empty or whitespace-only"):
            await cli_module._run(args)

    # NUL byte inline text
    args = cli_module.parse_args([*base, "--system-prompt", "abc\0def", "hi"])
    with pytest.raises(ValueError, match="NUL"):
        await cli_module._run(args)

    # Missing file
    args = cli_module.parse_args(
        [*base, "--system-prompt-file", str(tmp_path / "missing.txt"), "hi"]
    )
    with pytest.raises(FileNotFoundError, match="system prompt file not found"):
        await cli_module._run(args)

    # Directory path
    sub = tmp_path / "adir"
    sub.mkdir()
    args = cli_module.parse_args([*base, "--system-prompt-file", str(sub), "hi"])
    with pytest.raises(ValueError, match="is a directory"):
        await cli_module._run(args)

    # Empty and whitespace-only files
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    ws_file = tmp_path / "ws.txt"
    ws_file.write_text(" \n\t ", encoding="utf-8")
    for path in (empty_file, ws_file):
        args = cli_module.parse_args([*base, "--system-prompt-file", str(path), "hi"])
        with pytest.raises(ValueError, match="empty or whitespace-only"):
            await cli_module._run(args)

    # Unreadable file (when not running as root)
    unreadable = tmp_path / "unreadable.txt"
    unreadable.write_text("secret", encoding="utf-8")
    unreadable.chmod(0o000)
    try:
        args = cli_module.parse_args([*base, "--system-prompt-file", str(unreadable), "hi"])
        with pytest.raises(PermissionError):
            await cli_module._run(args)
    finally:
        unreadable.chmod(0o644)

    # Non-UTF-8 file
    binary = tmp_path / "bad.bin"
    binary.write_bytes(b"\xff\xfe\x00")
    args = cli_module.parse_args([*base, "--system-prompt-file", str(binary), "hi"])
    with pytest.raises(UnicodeDecodeError):
        await cli_module._run(args)

    # Both system prompt and prompt reading stdin
    for flag in ("--system-prompt", "--system-prompt-file"):
        monkeypatch.setattr("sys.stdin", io.StringIO("content"))
        args = cli_module.parse_args([*base, flag, "-", "-"])
        with pytest.raises(ValueError, match="cannot read both"):
            await cli_module._run(args)

    # Empty stdin for system prompt
    for flag in ("--system-prompt", "--system-prompt-file"):
        monkeypatch.setattr("sys.stdin", io.StringIO("   \n"))
        args = cli_module.parse_args([*base, flag, "-", "hi"])
        with pytest.raises(ValueError, match="stdin must not be empty"):
            await cli_module._run(args)


def test_spawn_help_documents_system_prompt_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli_module.parse_args(["spawn", "--help"])
    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    assert "--system-prompt" in help_text
    assert "--system-prompt-file" in help_text


@pytest.mark.asyncio
async def test_fork_cli_parses_options_prompt_and_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            assert state_dir == tmp_path

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    monkeypatch.setenv("PATH", "/opt/caller/bin:/usr/bin")
    monkeypatch.setattr(
        cli_module.shutil, "which", lambda c, path=None: "/bin/echo" if c == "echo" else None
    )
    resolved_echo = str(Path("/bin").resolve() / "echo")
    other_dir = tmp_path / "other"
    other_dir.mkdir()

    args = cli_module.parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "fork",
            "src-worker",
            "--name",
            "child-1",
            "--cwd",
            str(other_dir),
            "--model",
            "sonnet",
            "--reasoning-effort",
            "high",
            "--system-prompt",
            "Extra guidance",
            "--tag",
            "branch-a",
            "--arm-deadline",
            "15m",
            "Continue from here",
            "--arm",
            "echo",
            "--flag",
            "done",
        ]
    )
    await cli_module._run(args)
    op, params = requests[-1]
    assert op == "fork"
    assert params["source"] == "src-worker"
    assert params["name"] == "child-1"
    assert params["workspace"] == str(other_dir.resolve())
    assert params["config_overrides"] == {
        "model": "sonnet",
        "reasoning_effort": "high",
        "system_prompt": "Extra guidance",
    }
    assert params["prompt"] == "Continue from here"
    assert params["attribution_tag"] == "branch-a"
    assert params["arm"] == {
        "argv": [resolved_echo, "--flag", "done"],
        "cwd": str(Path.cwd()),
        "deadline": 900.0,
        "path": "/opt/caller/bin:/usr/bin",
    }

    # Omitting optional flags sends None workspace and empty overrides
    args2 = cli_module.parse_args(
        ["--state-dir", str(tmp_path), "fork", "src-worker", "--name", "child-2"]
    )
    await cli_module._run(args2)
    _, params2 = requests[-1]
    assert params2["workspace"] is None
    assert params2["config_overrides"] == {}
    assert params2["prompt"] is None
    assert "arm" not in params2

    # Dash-prefixed prompt after '--' followed by --arm
    args3 = cli_module.parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "fork",
            "src-worker",
            "--name",
            "child-3",
            "--",
            "--arm",
            "--arm",
            "echo",
            "ok",
        ]
    )
    await cli_module._run(args3)
    _, params3 = requests[-1]
    assert params3["prompt"] == "--arm"
    assert params3["arm"]["argv"] == [resolved_echo, "ok"]


@pytest.mark.asyncio
async def test_set_model_cli_parses_and_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    class RecordingClient:
        def __init__(self, state_dir: Path) -> None:
            assert state_dir == tmp_path

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            requests.append((operation, params))
            return {}

    monkeypatch.setattr(cli_module, "Client", RecordingClient)
    args = cli_module.parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "set-model",
            "worker-1",
            "--model",
            "gpt-6-luna",
            "--reasoning-effort",
            "low",
        ]
    )
    await cli_module._run(args)
    assert requests[-1] == (
        "set_model",
        {"reference": "worker-1", "model": "gpt-6-luna", "reasoning_effort": "low"},
    )

    args_no_effort = cli_module.parse_args(
        ["--state-dir", str(tmp_path), "set-model", "worker-1", "--model", "haiku"]
    )
    await cli_module._run(args_no_effort)
    assert requests[-1] == ("set_model", {"reference": "worker-1", "model": "haiku"})

    # Reject blank model before hitting daemon
    bad_args = cli_module.parse_args(
        ["--state-dir", str(tmp_path), "set-model", "worker-1", "--model", "   "]
    )
    with pytest.raises(ValueError, match="model"):
        await cli_module._run(bad_args)


def test_fork_and_set_model_help(capsys: pytest.CaptureFixture[str]) -> None:
    for cmd, expected in (
        ("fork", ("--name", "--cwd", "--model", "--reasoning-effort", "--system-prompt", "--arm")),
        ("set-model", ("--model", "--reasoning-effort")),
    ):
        with pytest.raises(SystemExit) as caught:
            cli_module.parse_args([cmd, "--help"])
        assert caught.value.code == 0
        out = capsys.readouterr().out
        for flag in expected:
            assert flag in out


@pytest.mark.asyncio
async def test_fork_source_first_normalization_for_python_312_and_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    _, subparsers = cli_module._build_parsers()
    fork_parser = subparsers["fork"]

    # Options must precede both positionals so Python 3.11/3.12 argparse accepts them.
    assert cli_module._normalize_fork_args(
        ["source", "--name", "child", "remember"], fork_parser
    ) == ["--name", "child", "source", "remember"]
    assert cli_module._normalize_fork_args(
        ["source", "--name", "child", "--system-prompt-file", "-", "-"], fork_parser
    ) == ["--name", "child", "--system-prompt-file", "-", "source", "-"]
    assert cli_module._normalize_fork_args(
        ["source", "--name", "child", "--", "--arm"], fork_parser
    ) == ["--name", "child", "--", "source", "--arm"]
    # Missing value for trailing 1-arity option must not swallow a positional.
    assert cli_module._normalize_fork_args(["source", "--name", "child", "--cwd"], fork_parser) == [
        "source",
        "--name",
        "child",
        "--cwd",
    ]

    class RefusingClient:
        def __init__(self, state_dir: Path) -> None:
            del state_dir

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("must not reach daemon")

    monkeypatch.setattr(cli_module, "Client", RefusingClient)
    monkeypatch.setattr("sys.stdin", io.StringIO("content"))
    dual_stdin = cli_module.parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "fork",
            "source",
            "--name",
            "child",
            "--system-prompt-file",
            "-",
            "-",
        ]
    )
    assert dual_stdin.source == "source"
    assert dual_stdin.system_prompt_file == "-"
    assert dual_stdin.prompt == "-"
    with pytest.raises(ValueError, match="cannot read both"):
        await cli_module._run(dual_stdin)

    for bad_argv in (
        ["fork", "source", "--name", "child", "--cwd"],
        ["fork", "source", "--name", "child", "p1", "p2"],
        ["fork", "source", "--name", "child", "--tag", "--arm", "Fix bug"],
    ):
        with pytest.raises(SystemExit) as caught:
            cli_module.parse_args(bad_argv)
        assert caught.value.code == 2


@pytest.mark.asyncio
async def test_spawn_bare_flag_passes_config_and_agy_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []

    class FakeClient:
        def __init__(self, state_dir: Path) -> None:
            self.state_dir = state_dir

        async def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
            sent.append((method, params))
            return {"ok": True}

    monkeypatch.setattr(cli_module, "Client", FakeClient)
    monkeypatch.setenv("DAEMOND_BARE_ROOT", str(tmp_path / "bare-root"))

    for provider in ("claude", "codex", "agy"):
        args = cli_module.parse_args(
            [
                "--state-dir",
                str(tmp_path),
                "spawn",
                "--name",
                f"lean-{provider}",
                "--provider",
                provider,
                "--bare",
                "--cwd",
                str(tmp_path),
                "Do work.",
            ]
        )
        await cli_module._run(args)

    assert len(sent) == 3
    by_provider = {params["provider"]: params["config"] for _, params in sent}
    for provider in ("claude", "codex", "agy"):
        assert by_provider[provider]["bare"] is True

    agy_cmd = by_provider["agy"]["acp_command"]
    assert "--gemini-dir" in agy_cmd
    assert str(tmp_path / "bare-root" / "agy") in agy_cmd
    assert "--include-default-customizations=false" in agy_cmd

    # Omitting --bare omits bare from config
    plain_args = cli_module.parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "spawn",
            "--name",
            "plain",
            "--provider",
            "claude",
            "--cwd",
            str(tmp_path),
        ]
    )
    await cli_module._run(plain_args)
    assert "bare" not in sent[-1][1]["config"]
