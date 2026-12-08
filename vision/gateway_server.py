"""Load secrets and run the LiteLLM Proxy process."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from vision.secrets import SecretStoreError, load_runtime_secrets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LITELLM_EXECUTABLE = PROJECT_ROOT / ".venv" / "Scripts" / "litellm.exe"
CONFIG_FILE = PROJECT_ROOT / "config.yaml"


def main() -> int:
    if not LITELLM_EXECUTABLE.is_file():
        raise FileNotFoundError(f"LiteLLM executable not found: {LITELLM_EXECUTABLE}")
    if not CONFIG_FILE.is_file():
        raise FileNotFoundError(f"LiteLLM configuration not found: {CONFIG_FILE}")

    load_runtime_secrets(
        required=("DATABASE_URL", "LITELLM_MASTER_KEY", "LITELLM_SALT_KEY")
    )
    command = [
        str(LITELLM_EXECUTABLE),
        "--config",
        str(CONFIG_FILE),
        "--host",
        "127.0.0.1",
        "--port",
        "4000",
    ]
    return subprocess.call(command, cwd=PROJECT_ROOT, env=os.environ.copy())


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SecretStoreError as exc:
        raise SystemExit(str(exc)) from exc
