"""Compila el .exe (en Windows) y arma el zip portable: ``python build.py``."""

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "TranslateHub"
EXE = NAME + (".exe" if sys.platform == "win32" else "")


def main() -> None:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    args = [
        sys.executable, "-m", "PyInstaller", "launcher.py",
        "--name", NAME, "--onedir", "--console", "--noconfirm", "--clean",
        "--hidden-import", "tui", "--hidden-import", "run",
        "--collect-submodules", "app", "--collect-submodules", "uvicorn",
        "--collect-all", "transformers", "--collect-all", "textual",
        "--collect-all", "sentencepiece", "--collect-all", "sacremoses",
        "--collect-all", "kernels", "--recursive-copy-metadata", "kernels",
        "--recursive-copy-metadata", "transformers",
    ]
    subprocess.run(args, cwd=ROOT, check=True)

    target = ROOT / "dist" / NAME
    # Autoprueba ANTES de añadir nada: falla el build si el ejecutable no funciona.
    shutil.copy(ROOT / "model_info.json", target)
    subprocess.run([str(target / EXE), "--self-test"], check=True, timeout=600)
    (target / "translator.log").unlink(missing_ok=True)

    env = (ROOT / ".env.example").read_text("utf-8")
    env = re.sub(r"(?m)^(TRANSLATOR_PRELOAD_MODEL=)", r"# \1", env)  # el zip va sin modelos
    (target / ".env").write_text(env, "utf-8")
    (target / "models").mkdir(exist_ok=True)
    (target / "models" / "LEEME.txt").write_text("Aquí se guardan los modelos.\n", "utf-8")

    archive = shutil.make_archive(
        str(ROOT / "dist" / f"{NAME}-v{version}-ONLY-CPU"), "zip", ROOT / "dist", NAME
    )
    print(f"Listo: {archive}")


if __name__ == "__main__":
    main()
