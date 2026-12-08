import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import yaml

from vision.gateway_server import main
from vision.secrets import SecretStoreError


class GatewayServerStartupTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.executable = root / "litellm.exe"
        self.executable.touch()
        self.config = root / "config.yaml"
        self.config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": "cloud",
                            "litellm_params": {
                                "model": "openrouter/test:free",
                                "api_key": "os.environ/OPENROUTER_API_KEY",
                            },
                        }
                    ],
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        "store_model_in_db": True,
                    },
                }
            ),
            encoding="utf-8",
        )
        self.executable_patch = patch(
            "vision.gateway_server.LITELLM_EXECUTABLE", self.executable
        )
        self.project_patch = patch("vision.gateway_server.PROJECT_ROOT", root)
        self.config_patch = patch("vision.gateway_server.CONFIG_FILE", self.config)
        self.secrets_patch = patch("vision.gateway_server.load_runtime_secrets")
        self.executable_patch.start()
        self.project_patch.start()
        self.config_patch.start()
        self.load_secrets = self.secrets_patch.start()
        self.addCleanup(self.executable_patch.stop)
        self.addCleanup(self.project_patch.stop)
        self.addCleanup(self.config_patch.stop)
        self.addCleanup(self.secrets_patch.stop)

    def test_both_database_credentials_keep_postgres_and_admin_ui(self):
        environment = {
            "LITELLM_MASTER_KEY": "master-secret",
            "DATABASE_URL": "postgres-secret",
            "LITELLM_SALT_KEY": "salt-secret",
            "DISABLE_ADMIN_UI": "true",
        }
        with patch.dict(os.environ, environment, clear=True):
            with patch("vision.gateway_server.subprocess.call", return_value=0) as call:
                self.assertEqual(main(), 0)

        command = call.call_args.args[0]
        runtime_environment = call.call_args.kwargs["env"]
        self.assertIn(str(self.config), command)
        self.assertEqual(runtime_environment["DISABLE_ADMIN_UI"], "false")
        self.assertEqual(runtime_environment["DATABASE_URL"], "postgres-secret")
        self.assertEqual(runtime_environment["LITELLM_SALT_KEY"], "salt-secret")
        self.load_secrets.assert_called_once_with(
            required=("LITELLM_MASTER_KEY",)
        )

    def test_neither_database_credential_disables_database_and_admin_ui(self):
        environment = {
            "LITELLM_MASTER_KEY": "master-secret",
            "OPENROUTER_API_KEY": "provider-secret",
            "DATABASE_URL": "",
            "LITELLM_SALT_KEY": "",
        }
        observed_config = {}

        def inspect_command(command, *, cwd, env):
            config_path = Path(command[command.index("--config") + 1])
            observed_config["path"] = config_path
            observed_config["config"] = yaml.safe_load(
                config_path.read_text(encoding="utf-8")
            )
            observed_config["text"] = config_path.read_text(encoding="utf-8")
            observed_config["admin_ui"] = env["DISABLE_ADMIN_UI"]
            return 0

        output = StringIO()
        with patch.dict(os.environ, environment, clear=True):
            with patch(
                "vision.gateway_server.subprocess.call",
                side_effect=inspect_command,
            ):
                with redirect_stdout(output):
                    self.assertEqual(main(), 0)

        general_settings = observed_config["config"]["general_settings"]
        self.assertNotIn("database_url", general_settings)
        self.assertNotIn("store_model_in_db", general_settings)
        self.assertEqual(
            observed_config["config"]["model_list"][0]["litellm_params"]["api_key"],
            "os.environ/OPENROUTER_API_KEY",
        )
        self.assertNotIn("master-secret", observed_config["text"])
        self.assertNotIn("provider-secret", observed_config["text"])
        self.assertEqual(observed_config["admin_ui"], "true")
        self.assertFalse(observed_config["path"].exists())
        self.assertEqual(output.getvalue(), "")
        self.load_secrets.assert_called_once_with(
            required=("LITELLM_MASTER_KEY",)
        )

    def test_temporary_config_is_deleted_when_gateway_process_fails(self):
        environment = {
            "LITELLM_MASTER_KEY": "master-secret",
            "OPENROUTER_API_KEY": "provider-secret",
        }
        with patch.dict(os.environ, environment, clear=True):
            with patch(
                "vision.gateway_server.subprocess.call",
                side_effect=RuntimeError("gateway exited"),
            ) as call:
                with self.assertRaisesRegex(RuntimeError, "gateway exited"):
                    main()

        command = call.call_args.args[0]
        config_path = Path(command[command.index("--config") + 1])
        self.assertFalse(config_path.exists())

    def test_salt_without_database_warns_and_starts_without_database(self):
        environment = {
            "LITELLM_MASTER_KEY": "master-secret",
            "LITELLM_SALT_KEY": "salt-secret",
        }
        observed_config = {}

        def inspect_command(command, *, cwd, env):
            config_path = Path(command[command.index("--config") + 1])
            observed_config["path"] = config_path
            observed_config["config"] = yaml.safe_load(
                config_path.read_text(encoding="utf-8")
            )
            observed_config["admin_ui"] = env["DISABLE_ADMIN_UI"]
            return 0

        output = StringIO()
        with patch.dict(os.environ, environment, clear=True):
            with patch(
                "vision.gateway_server.subprocess.call",
                side_effect=inspect_command,
            ):
                with redirect_stdout(output):
                    self.assertEqual(main(), 0)

        general_settings = observed_config["config"]["general_settings"]
        self.assertNotIn("database_url", general_settings)
        self.assertNotIn("store_model_in_db", general_settings)
        self.assertEqual(observed_config["admin_ui"], "true")
        self.assertFalse(observed_config["path"].exists())
        self.assertEqual(
            output.getvalue(),
            "Warning: LITELLM_SALT_KEY is set but unused because "
            "DATABASE_URL is absent.\n",
        )

    def test_database_without_salt_stops_and_names_missing_secret(self):
        environment = {
            "LITELLM_MASTER_KEY": "master-secret",
            "DATABASE_URL": "postgres-secret",
        }
        with patch.dict(os.environ, environment, clear=True):
            with patch("vision.gateway_server.subprocess.call") as call:
                with self.assertRaisesRegex(
                    SecretStoreError,
                    r"Missing LITELLM_SALT_KEY.*vision\.secrets_cli set LITELLM_SALT_KEY",
                ) as failure:
                    main()
        call.assert_not_called()
        self.assertNotIn("postgres-secret", str(failure.exception))


if __name__ == "__main__":
    unittest.main()
