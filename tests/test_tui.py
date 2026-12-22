import subprocess
import sys

import pytest

from app.config import PROJECT_ROOT
from app.core.exceptions import ModelNotAvailableError

pytest.importorskip("textual")


def test_disabled_model_is_hidden_and_not_served(manager):
    manager.preload("opus-mt-en-es")
    manager.set_enabled("opus-mt-en-es", False)
    assert "opus-mt-en-es" not in [m["model_id"] for m in manager.list_models(local_only=True)]
    with pytest.raises(ModelNotAvailableError):
        manager.translate_batch("opus-mt-en-es", ["hi"])  # aunque ya esté en RAM
    manager.set_enabled("opus-mt-en-es", True)
    assert manager.is_model_available("opus-mt-en-es")


def test_delete_model(manager):
    manager.delete_model("opus-mt-en-es")
    assert manager.get_download_state("opus-mt-en-es") == "missing"


def test_importing_tui_does_not_go_offline_or_load_hf():
    code = (
        "import os, sys; os.environ.pop('HF_HUB_OFFLINE', None); import tui; "
        "assert 'run' not in sys.modules and 'huggingface_hub' not in sys.modules; "
        "assert 'HF_HUB_OFFLINE' not in os.environ"
    )
    subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, check=True)


async def test_menu_and_models_screen(monkeypatch):
    import tui

    app = tui.TranslateHubApp()
    async with app.run_test() as pilot:
        await pilot.press("down", "enter")
        await pilot.pause()
        assert isinstance(app.screen, tui.ModelsScreen)
        assert app.screen.query_one("DataTable").row_count == 3
        await pilot.press("escape")
        assert isinstance(app.screen, tui.MenuScreen)

    monkeypatch.setattr(tui, "AUTO_SECONDS", 1)
    app = tui.TranslateHubApp()
    async with app.run_test() as pilot:
        await pilot.pause(1.5)
    assert app.return_value == "deploy"
