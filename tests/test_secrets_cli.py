import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from vision.secrets_cli import main


class SecretsCliTests(unittest.TestCase):
    def test_set_does_not_echo_secret(self):
        output = io.StringIO()
        with patch("vision.secrets_cli.getpass.getpass", side_effect=["not-for-output", "not-for-output"]):
            with patch("vision.secrets_cli.set_secret") as store:
                with redirect_stdout(output):
                    result = main(["set", "OPENROUTER_API_KEY"])
        self.assertEqual(result, 0)
        store.assert_called_once_with("OPENROUTER_API_KEY", "not-for-output")
        self.assertNotIn("not-for-output", output.getvalue())

    def test_check_reports_presence_without_printing_secret(self):
        output = io.StringIO()
        with patch("vision.secrets_cli.get_secret", return_value="not-for-output"):
            with redirect_stdout(output):
                result = main(["check", "OPENROUTER_API_KEY"])
        self.assertEqual(result, 0)
        self.assertIn("OPENROUTER_API_KEY: set", output.getvalue())
        self.assertNotIn("not-for-output", output.getvalue())

    def test_delete_removes_named_secret_without_printing_values(self):
        output = io.StringIO()
        with patch("vision.secrets_cli.delete_secret") as delete:
            with redirect_stdout(output):
                result = main(["delete", "DATABASE_URL"])

        self.assertEqual(result, 0)
        delete.assert_called_once_with("DATABASE_URL")
        self.assertIn(
            "Deleted DATABASE_URL from Windows Credential Manager.",
            output.getvalue(),
        )
        self.assertNotIn("postgres-secret", output.getvalue())


if __name__ == "__main__":
    unittest.main()
