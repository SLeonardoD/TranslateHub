"""TUI unificada: desplegar la API o gestionar modelos.

Este módulo NO importa ``run`` al cargarse: ``run`` activa el modo offline de Hugging Face.
Las descargas van en un proceso aparte, así este nunca importa ``huggingface_hub``.
"""

import os
import subprocess
import sys

from textual import work
from textual.app import App, ComposeResult
from textual.screen import Screen
from textual.widgets import DataTable, Footer, OptionList, Static

from app.core.exceptions import CatalogError
from app.core.model_manager import ModelManager
from app.crash import write_log

AUTO_SECONDS = 10


class MenuScreen(Screen):
    def compose(self) -> ComposeResult:
        yield Static("TranslateHub\n")
        yield OptionList("Deploy API", "Model Manager")
        yield Static("", id="countdown")

    def on_mount(self) -> None:
        self.left = AUTO_SECONDS
        self.query_one(OptionList).highlighted = 0
        self.timer = self.set_interval(1, self.tick)
        self.show()

    def show(self) -> None:
        self.query_one("#countdown", Static).update(
            f"\nDeploy API en {self.left} s (pulsa cualquier tecla para detener)"
        )

    def stop_countdown(self) -> None:
        if self.timer is not None:
            self.timer.stop()
            self.timer = None
            self.query_one("#countdown", Static).update("\n↑/↓ elegir · Enter confirmar · q salir")

    def tick(self) -> None:
        self.left -= 1
        if self.left <= 0:
            self.app.exit("deploy")
        else:
            self.show()

    def on_key(self, event) -> None:
        self.stop_countdown()
        if event.key == "q":
            self.app.exit(None)

    def on_click(self) -> None:
        self.stop_countdown()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.stop_countdown()
        if event.option_index == 0:
            self.app.exit("deploy")
        else:
            self.app.push_screen(ModelsScreen())


class ModelsScreen(Screen):
    BINDINGS = [
        ("d", "download", "Descargar/reparar"),
        ("space", "toggle", "Activar/desactivar"),
        ("x", "delete", "Eliminar"),
        ("escape", "back", "Volver"),
    ]

    def compose(self) -> ComposeResult:
        yield DataTable(cursor_type="row")
        yield Static("", id="status")
        yield Footer()

    def on_mount(self) -> None:
        self.busy = False
        self.confirm: str | None = None
        try:
            self.manager = ModelManager()
        except CatalogError as exc:
            self.manager = None
            write_log(f"Model Manager: {exc}")
            self.say(str(exc))
            return
        self.query_one(DataTable).add_columns("Modelo", "Tier", "Estado", "API", "Tamaño")
        self.refresh_table()

    def say(self, text: str) -> None:
        self.query_one("#status", Static).update(text)

    def refresh_table(self) -> None:
        table = self.query_one(DataTable)
        row = table.cursor_row
        table.clear()
        disabled = self.manager.disabled_ids()
        names = {"ok": "descargado", "incomplete": "incompleto", "missing": "no descargado"}
        for info in self.manager.list_models():
            mid = info["model_id"]
            state = self.manager.get_download_state(mid)
            path = self.manager._get_local_path(mid)
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            api = "desactivado" if mid in disabled else "sí" if state == "ok" else "no"
            table.add_row(
                mid, info.get("tier", "?"), names[state], api,
                f"{size / 1024**2:.0f} MB" if size else "-", key=mid,
            )
        table.move_cursor(row=row)

    def selected(self) -> str | None:
        """Modelo bajo el cursor, o None si no se puede actuar ahora."""
        if self.manager is None or self.busy:
            return None
        table = self.query_one(DataTable)
        return table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value

    def action_toggle(self) -> None:
        if mid := self.selected():
            try:
                self.manager.set_enabled(mid, mid in self.manager.disabled_ids())
            except OSError as exc:
                write_log(f"No se pudo guardar el estado de '{mid}': {exc}")
                self.say(f"No se pudo guardar: {exc}")
            self.refresh_table()

    def action_delete(self) -> None:
        if not (mid := self.selected()):
            return
        if self.confirm != mid:
            self.confirm = mid
            self.say(f"Pulsa x otra vez para eliminar '{mid}' del disco.")
            return
        self.confirm = None
        try:
            self.manager.delete_model(mid)
            self.say(f"'{mid}' eliminado.")
        except OSError as exc:
            write_log(f"No se pudo eliminar '{mid}': {exc}")
            self.say(f"No se pudo eliminar (¿está en uso por la API?): {exc}")
        self.refresh_table()

    def on_data_table_row_highlighted(self) -> None:
        self.confirm = None

    def action_download(self) -> None:
        if mid := self.selected():
            self.busy = True
            self.say(f"Descargando '{mid}'... (puede tardar varios minutos)")
            self.download(mid)

    @work(thread=True)
    def download(self, mid: str) -> None:
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "0",
            "TRANSFORMERS_OFFLINE": "0",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        frozen = getattr(sys, "frozen", False)  # .exe: se relanza a sí mismo
        command = [sys.executable] + ([] if frozen else [os.path.abspath(__file__)])
        try:
            result = subprocess.run(
                [*command, "--download", mid],
                env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            output = (result.stdout + result.stderr).strip()
            if result.returncode:
                write_log(f"Falló la descarga de '{mid}' (código {result.returncode}):\n{output}")
        except OSError as exc:
            output = f"No se pudo iniciar la descarga: {exc}"
            write_log(output)
        lines = output.splitlines()
        self.app.call_from_thread(self.finished, lines[-1] if lines else "Sin respuesta.")

    def finished(self, message: str) -> None:
        self.busy = False
        self.say(message)
        self.refresh_table()

    def action_back(self) -> None:
        if self.busy:
            self.say("Espera a que termine la descarga.")
        else:
            self.app.pop_screen()


class TranslateHubApp(App):
    error: Exception | None = None

    def _handle_exception(self, error: Exception) -> None:
        self.error = error  # para dejarlo también en el log
        super()._handle_exception(error)

    def on_mount(self) -> None:
        self.push_screen(MenuScreen())


def main() -> bool:
    """Devuelve True si se llegó a desplegar la API."""
    if sys.argv[1:2] == ["--download"]:
        from app.core.model_manager import _cli

        for stream in (sys.stdout, sys.stderr):
            stream.reconfigure(encoding="utf-8", errors="replace")  # el .exe ignora PYTHONIOENCODING
        sys.exit(_cli(["download", *sys.argv[2:]]))
    app = TranslateHubApp()
    choice = app.run()
    if app.error is not None:
        raise app.error
    if choice == "deploy":
        import run  # noqa: I001  (debe ir primero: activa el modo offline)

        # Si falta un componente, mejor saberlo ahora que en la primera traducción.
        import sentencepiece  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401

        run.main([])
        return True
    return False


if __name__ == "__main__":
    main()
