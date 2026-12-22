"""Registro de fallos. Solo usa la biblioteca estándar: debe funcionar aunque falte todo lo demás."""

import os
import sys
import tempfile
import time
from pathlib import Path


def root_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def write_log(message: str) -> Path | None:
    """Añade ``message`` a translator.log (o a la carpeta temporal si no se puede escribir)."""
    config = sys.modules.get("app.config")
    try:
        chosen = config.settings.resolve_log_file() if config else None
    except AttributeError:
        chosen = None
    fallback = Path(tempfile.gettempdir()) / "translatehub-error.log"
    for path in (chosen or root_dir() / "translator.log", fallback):
        try:
            with open(path, "a", encoding="utf-8", errors="replace") as handle:
                handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} ERROR   {message}{os.linesep}")
            return path
        except OSError:
            continue
    return None
