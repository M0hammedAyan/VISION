"""Load secrets and run the LiteLLM Proxy process."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import yaml

from vision.constants import GATEWAY_HOST, GATEWAY_PORT
from vision.secrets import SecretStoreError, load_runtime_secrets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LITELLM_EXECUTABLE = PROJECT_ROOT / ".venv" / "Scripts" / "litellm.exe"
CONFIG_FILE = PROJECT_ROOT / "config.yaml"


def _database_credentials_present() -> bool:
    database_url_present = bool(os.environ.get("DATABASE_URL", "").strip())
    salt_key_present = bool(os.environ.get("LITELLM_SALT_KEY", "").strip())
    if database_url_present and salt_key_present:
        return True
    if not database_url_present:
        if salt_key_present:
            print(
                "Warning: LITELLM_SALT_KEY is set but unused because "
                "DATABASE_URL is absent."
            )
        return False

    raise SecretStoreError(
        "PostgreSQL and the Admin UI require both DATABASE_URL and "
        "LITELLM_SALT_KEY. Missing LITELLM_SALT_KEY. Set it with: "
        "python -m vision.secrets_cli set LITELLM_SALT_KEY"
    )


def _config_without_database() -> Path:
    with CONFIG_FILE.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid LiteLLM configuration in {CONFIG_FILE}.")
    general_settings = config.get("general_settings")
    if not isinstance(general_settings, dict):
        raise ValueError(
            f"Missing general_settings in LiteLLM configuration {CONFIG_FILE}."
        )
    general_settings.pop("database_url", None)
    general_settings.pop("store_model_in_db", None)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".yaml",
        prefix=".vision-gateway-",
        dir=PROJECT_ROOT,
        delete=False,
    ) as config_file:
        yaml.safe_dump(config, config_file, sort_keys=False)
        return Path(config_file.name)


def main() -> int:
    if not LITELLM_EXECUTABLE.is_file():
        raise FileNotFoundError(f"LiteLLM executable not found: {LITELLM_EXECUTABLE}")
    if not CONFIG_FILE.is_file():
        raise FileNotFoundError(f"LiteLLM configuration not found: {CONFIG_FILE}")

    load_runtime_secrets(required=("LITELLM_MASTER_KEY",))
    database_enabled = _database_credentials_present()
    runtime_env = os.environ.copy()
    runtime_env["DISABLE_ADMIN_UI"] = "false" if database_enabled else "true"
    runtime_config = CONFIG_FILE
    temporary_config: Path | None = None

    if not database_enabled:
        temporary_config = _config_without_database()
        runtime_config = temporary_config

    command = [
        str(LITELLM_EXECUTABLE),
        "--config",
        str(runtime_config),
        "--host",
        GATEWAY_HOST,
        "--port",
        str(GATEWAY_PORT),
    ]
    try:
        return subprocess.call(command, cwd=PROJECT_ROOT, env=runtime_env)
    finally:
        if temporary_config is not None:
            temporary_config.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SecretStoreError as exc:
        raise SystemExit(str(exc)) from exc
