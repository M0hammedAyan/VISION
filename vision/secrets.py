"""Windows Credential Manager access for VISION runtime secrets."""

from __future__ import annotations

import os
from typing import Iterable

SERVICE_NAME = "ProjectVISION"
SECRET_NAMES = frozenset(
    {
        "CF_ACCOUNT_ID",
        "CF_API_TOKEN",
        "DATABASE_URL",
        "LITELLM_MASTER_KEY",
        "LITELLM_SALT_KEY",
        "OPENROUTER_API_KEY",
    }
)


class SecretStoreError(RuntimeError):
    """Raised when a credential cannot be safely read or written."""


def _validate_name(name: str) -> None:
    if name not in SECRET_NAMES:
        raise ValueError(f"Unsupported secret name: {name!r}.")


def _keyring_module():
    if os.name != "nt":
        raise SecretStoreError("Project VISION secrets require Windows Credential Manager.")
    try:
        import keyring
    except ImportError as exc:
        raise SecretStoreError(
            "The keyring package is not installed. Install requirements.txt first."
        ) from exc

    backend = keyring.get_keyring()
    if "windows" not in type(backend).__module__.casefold():
        raise SecretStoreError(
            "keyring is not using the Windows Credential Manager backend."
        )
    return keyring


def get_secret(name: str) -> str | None:
    """Return a secret from the environment or Windows Credential Manager."""
    _validate_name(name)
    value = os.environ.get(name)
    if value:
        return value
    return _keyring_module().get_password(SERVICE_NAME, name)


def set_secret(name: str, value: str) -> None:
    """Store a secret in Windows Credential Manager without logging it."""
    _validate_name(name)
    if not value.strip():
        raise ValueError("Secret value cannot be empty.")
    _keyring_module().set_password(SERVICE_NAME, name, value)


def delete_secret(name: str) -> None:
    """Delete a stored Credential Manager secret."""
    _validate_name(name)
    keyring = _keyring_module()
    try:
        keyring.delete_password(SERVICE_NAME, name)
    except keyring.errors.PasswordDeleteError:
        return


def load_runtime_secrets(required: Iterable[str] = ()) -> None:
    """Load available credentials into this process environment."""
    required_names = set(required)
    unsupported = required_names - SECRET_NAMES
    if unsupported:
        raise ValueError(f"Unsupported required secret names: {sorted(unsupported)}.")

    missing: list[str] = []
    for name in SECRET_NAMES:
        value = get_secret(name)
        if value:
            os.environ[name] = value
        elif name in required_names:
            missing.append(name)

    if missing:
        names = ", ".join(sorted(missing))
        raise SecretStoreError(f"Required credentials are missing: {names}.")
