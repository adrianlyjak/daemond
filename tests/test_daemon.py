from __future__ import annotations

from daemond.daemon import DEFAULT_IDLE_TIMEOUT_SECONDS, idle_timeout_from_env


def test_idle_timeout_from_env_defaults_when_unset(monkeypatch) -> None:
    monkeypatch.delenv("DAEMOND_IDLE_TIMEOUT_SECONDS", raising=False)
    assert idle_timeout_from_env() == DEFAULT_IDLE_TIMEOUT_SECONDS


def test_idle_timeout_from_env_reads_valid_value(monkeypatch) -> None:
    monkeypatch.setenv("DAEMOND_IDLE_TIMEOUT_SECONDS", "60")
    assert idle_timeout_from_env() == 60.0


def test_idle_timeout_from_env_zero_disables(monkeypatch) -> None:
    monkeypatch.setenv("DAEMOND_IDLE_TIMEOUT_SECONDS", "0")
    assert idle_timeout_from_env() == 0.0


def test_idle_timeout_from_env_rejects_negative(monkeypatch, capsys) -> None:
    monkeypatch.setenv("DAEMOND_IDLE_TIMEOUT_SECONDS", "-5")
    assert idle_timeout_from_env() == DEFAULT_IDLE_TIMEOUT_SECONDS
    assert "DAEMOND_IDLE_TIMEOUT_SECONDS" in capsys.readouterr().err


def test_idle_timeout_from_env_rejects_nonfinite_and_garbage(monkeypatch, capsys) -> None:
    for raw in ("nan", "inf", "not-a-number"):
        monkeypatch.setenv("DAEMOND_IDLE_TIMEOUT_SECONDS", raw)
        assert idle_timeout_from_env() == DEFAULT_IDLE_TIMEOUT_SECONDS
        assert "DAEMOND_IDLE_TIMEOUT_SECONDS" in capsys.readouterr().err


async def test_dispatch_exposes_history_of_a_tagged_worker(tmp_path) -> None:
    from daemond.daemon import Daemon
    from daemond.models import Provider
    from daemond.store import Store
    from daemond.supervisor import Supervisor

    store = Store(tmp_path / "state.sqlite3")
    store.create_worker(
        name="tagged",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        attribution_tag="team-alpha",
    )
    daemon = Daemon(tmp_path, Supervisor(store))

    result = await daemon.dispatch("history", {"reference": "tagged"})

    assert result["attribution"]["tag"] == "team-alpha"
    assert result["usage"]["counters"] == {}


async def test_dispatch_exposes_arms(tmp_path) -> None:
    import sys

    from daemond.daemon import Daemon
    from daemond.models import Provider
    from daemond.store import Store
    from daemond.supervisor import Supervisor

    store = Store(tmp_path / "state.sqlite3")
    store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    supervisor = Supervisor(store)
    daemon = Daemon(tmp_path, supervisor)
    armed = await daemon.dispatch(
        "arm",
        {
            "reference": "worker",
            "argv": [sys.executable, "-c", "pass"],
            "cwd": str(tmp_path),
            "deadline": 10,
        },
    )
    assert armed["worker_id"] == store.get_worker("worker").id
    assert (await daemon.dispatch("arms", {}))[0]["id"] == armed["id"]
    assert (await daemon.dispatch("status", {"reference": "worker"}))["arm"]["id"] == armed["id"]
    assert (await daemon.dispatch("disarm", {"reference": "worker"}))["state"] in {
        "cancelled",
        "done",
        "due",
        "running",
    }
    await supervisor.close()
