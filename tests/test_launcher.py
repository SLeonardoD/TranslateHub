import sys

import pytest

import launcher
from app import crash

pytest.importorskip("textual")


@pytest.mark.parametrize(
    "failure, expected",
    [
        (ImportError("DLL load failed"), "Visual C++"),
        (SystemExit("config rota"), "config rota"),
    ],
)
def test_failures_are_shown_and_logged(failure, expected, monkeypatch, tmp_path, capsys):
    import tui

    def boom():
        raise failure

    monkeypatch.setattr(tui, "main", boom)
    monkeypatch.setattr(sys, "argv", ["x", "--child"])
    monkeypatch.setattr(crash, "root_dir", lambda: tmp_path)
    monkeypatch.delitem(sys.modules, "app.config", raising=False)
    assert launcher.run_child() == 1
    assert expected in capsys.readouterr().err
    assert expected in (tmp_path / "translator.log").read_text(encoding="utf-8")


def test_abrupt_exit_keeps_the_window(monkeypatch):
    class Dead:
        def __init__(self, *a, **k): ...
        def wait(self):
            return -11

    seen = []
    monkeypatch.setattr(launcher.subprocess, "Popen", Dead)
    monkeypatch.setattr(launcher.signal, "signal", lambda *a: None)
    monkeypatch.setattr(launcher, "report", seen.append)
    monkeypatch.setattr(launcher, "pause", lambda: seen.append("pausa"))
    assert launcher.supervise() == -11
    assert "-11" in seen[0] and seen[1] == "pausa"
