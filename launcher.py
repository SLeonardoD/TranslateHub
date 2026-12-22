"""Punto de entrada del .exe: la ventana no se cierra sin que se pueda leer qué pasó.

El programa corre en un proceso hijo. Así, incluso si muere de golpe (una DLL nativa que
falla), este proceso sigue vivo para avisar, registrarlo y esperar.
"""

import contextlib
import faulthandler
import multiprocessing
import os
import signal
import subprocess
import sys
import traceback

from app.crash import write_log

_DIRECT = ("--child", "--download", "--self-test")
_USER_CLOSED = 10  # el usuario salió desde el menú: se cierra sin preguntar


def hint(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, ImportError) or "dll" in text.lower() or "WinError 126" in text:
        return (
            "Falta un componente. Descomprime el zip ENTERO (con _internal), revisa si el "
            "antivirus borró algo e instala Microsoft Visual C++ Redistributable x64."
        )
    if isinstance(exc, PermissionError):
        return "Sin permisos. Mueve la carpeta fuera de 'Archivos de programa'."
    if isinstance(exc, MemoryError):
        return "Memoria insuficiente. Cierra otros programas o usa un modelo más pequeño."
    return "Revisa el detalle anterior y tu .env / model_info.json."


def report(message: str) -> None:
    print(f"\n❌ {message}", file=sys.stderr)
    path = write_log(message)
    if path:
        print(f"   Registrado en: {path}", file=sys.stderr)


def run_child() -> int:
    """Ejecuta la aplicación y convierte cualquier fallo en un mensaje y un código."""
    try:
        import tui

        if sys.argv[1:2] == ["--self-test"]:
            from app.selftest import self_test

            self_test()
            return 0
        sys.argv = [a for a in sys.argv if a != "--child"]
        deployed = tui.main()
        return 0 if deployed else _USER_CLOSED
    except KeyboardInterrupt:
        return 0
    except SystemExit as exc:
        if isinstance(exc.code, str):  # sys.exit("mensaje")
            report(exc.code)
            return 1
        return exc.code or 0
    except BaseException as exc:
        report(f"{traceback.format_exc()}\n{hint(exc)}")
        return 1


def pause() -> None:
    """Espera un Enter. Un Ctrl+C repetido no cierra la ventana."""
    print("\nPulsa Enter para cerrar esta ventana...", flush=True)
    try:
        import msvcrt
    except ImportError:
        with contextlib.suppress(EOFError, KeyboardInterrupt):
            input()
        return
    while msvcrt.kbhit():
        msvcrt.getwch()
    while msvcrt.getwch() != "\r":
        pass


def supervise() -> int:
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command.append(os.path.abspath(__file__))
    try:
        child = subprocess.Popen([*command, "--child"])
        signal.signal(signal.SIGINT, lambda *_: None)  # Ctrl+C lo atiende el hijo
        code = child.wait()
    except OSError as exc:
        report(f"No se pudo iniciar el programa: {exc}\n{hint(exc)}")
        code = 1
    else:
        if code == _USER_CLOSED:
            return 0
        if code == 0:
            print("\nEl programa ha terminado.")
        else:
            # Incluye cierres nativos, que no dejan traza de Python.
            report(f"El programa terminó con error (código {code}).")
    pause()
    return code


def main() -> None:
    multiprocessing.freeze_support()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if not (sys.argv[1:2] and sys.argv[1] in _DIRECT):
        sys.exit(supervise())
    if sys.argv[1] == "--download":
        import tui

        tui.main()
        return
    faulthandler.enable()
    sys.exit(run_child())


if __name__ == "__main__":
    main()
