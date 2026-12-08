import os
import unittest
from unittest.mock import patch

from vision.secrets import SecretStoreError, load_runtime_secrets


class LoadRuntimeSecretsTests(unittest.TestCase):
    def test_loads_required_secret_into_process_environment(self):
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": ""}):
            with patch("vision.secrets.get_secret", return_value="test-value"):
                load_runtime_secrets(required=("LITELLM_MASTER_KEY",))
            self.assertEqual(os.environ["LITELLM_MASTER_KEY"], "test-value")

    def test_missing_required_secret_fails_explicitly(self):
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": ""}):
            with patch("vision.secrets.get_secret", return_value=None):
                with self.assertRaisesRegex(SecretStoreError, "LITELLM_MASTER_KEY"):
                    load_runtime_secrets(required=("LITELLM_MASTER_KEY",))

    def test_rejects_unknown_required_secret(self):
        with self.assertRaisesRegex(ValueError, "Unsupported required"):
            load_runtime_secrets(required=("UNKNOWN_KEY",))


if __name__ == "__main__":
    unittest.main()
