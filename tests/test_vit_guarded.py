from pathlib import Path
import subprocess

import pytest

from project_rank import run_vit_guarded as guard


def mock_environment(monkeypatch, available):
    monkeypatch.setattr(guard, "checked_cgroup", lambda: Path("/fake"))
    monkeypatch.setattr(guard, "memory_snapshot", lambda _: {"host_available_bytes": next(available) * guard.GIB})


def test_guard_stops_queue_when_startup_headroom_is_too_low(monkeypatch, tmp_path):
    mock_environment(monkeypatch, iter([9]))
    monkeypatch.setattr(guard.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("Training started"))
    destination = tmp_path / "log"
    with pytest.raises(RuntimeError, match="Less than 10 GiB"):
        guard.run_guarded([Path("a.json")], destination, tmp_path)
    assert not destination.exists()


def test_guard_halts_training_on_two_low_memory_samples(monkeypatch, tmp_path):
    mock_environment(monkeypatch, iter([20, 20, 2, 2]))
    spawned, killed = [], []

    class Child:
        pid = 12
        returncode = None

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("dummy", timeout)
            self.returncode = -9
            return self.returncode

    def popen(args, **kwargs):
        assert kwargs["start_new_session"]
        spawned.append(args)
        return Child()

    monkeypatch.setattr(guard.subprocess, "Popen", popen)
    monkeypatch.setattr(guard.os, "killpg", lambda *args: killed.append(args))
    with pytest.raises(RuntimeError, match="two consecutive samples"):
        guard.run_guarded([Path("a.json"), Path("b.json")], tmp_path / "log", tmp_path)
    assert len(spawned) == 1 and killed == [(12, guard.signal.SIGKILL)]
    assert "Queue stopped" in (tmp_path / "log/queue.log").read_text()
    assert not (tmp_path / "log/memory_summary.json").exists()
