import os
import unittest
from unittest.mock import Mock, patch

from vision.secrets import (
    SERVICE_NAME,
    SecretStoreError,
    delete_secret,
    load_runtime_secrets,
)


class LoadRuntimeSecretsTests(unittest.TestCase):
    def test_loads_required_secret_into_process_environment(self):
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": ""}):
            with patch("vision.secrets.get_secret", return_value="test-value"):
                load_runtime_secrets(required=("LITELLM_MASTER_KEY",))
            self.assertEqual(os.environ["LITELLM_MASTER_KEY"], "test-value")

    def test_loads_database_credentials_from_secret_store(self):
        names = {"DATABASE_URL", "LITELLM_SALT_KEY"}
        with patch.dict(os.environ, {name: "" for name in names}):
            with patch(
                "vision.secrets.get_secret",
                side_effect=lambda name: f"stored-{name}",
            ):
                load_runtime_secrets(required=names)
            for name in names:
                self.assertEqual(os.environ[name], f"stored-{name}")

    def test_missing_required_secret_fails_explicitly(self):
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": ""}):
            with patch("vision.secrets.get_secret", return_value=None):
                with self.assertRaisesRegex(SecretStoreError, "LITELLM_MASTER_KEY"):
                    load_runtime_secrets(required=("LITELLM_MASTER_KEY",))

    def test_rejects_unknown_required_secret(self):
        with self.assertRaisesRegex(ValueError, "Unsupported required"):
            load_runtime_secrets(required=("UNKNOWN_KEY",))

    def test_delete_removes_only_the_named_credential(self):
        keyring = Mock()
        with patch("vision.secrets._keyring_module", return_value=keyring):
            delete_secret("DATABASE_URL")

        keyring.delete_password.assert_called_once_with(SERVICE_NAME, "DATABASE_URL")


if __name__ == "__main__":
    unittest.main()
