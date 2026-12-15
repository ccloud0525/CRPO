import os
from pathlib import Path


def python_executable(conda_path: str, conda_env: str) -> str:
    path = Path(conda_path).expanduser() / "envs" / conda_env / "bin" / "python"
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(f"Cannot execute {path}; check the Python tool's conda_path and conda_env.")
    return str(path)


def python_environment() -> dict[str, str]:
    # Do not forward trainer credentials. This is not a sandbox.
    keys = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TMP", "TEMP")
    return {key: os.environ[key] for key in keys if key in os.environ}
