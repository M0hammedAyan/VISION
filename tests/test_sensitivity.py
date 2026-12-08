import tempfile
import unittest
from pathlib import Path

from vision.sensitivity import detect_sensitive_entities


class SensitivityRuleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.contacts_path = Path(self.directory.name) / "contacts.yaml"
        self.contacts_path.write_text("names:\n  - Ayan Khan\n", encoding="utf-8")
        self.addCleanup(self.directory.cleanup)

    def detect(self, text):
        return detect_sensitive_entities(text, self.contacts_path)

    def test_detects_phone_with_indian_country_code(self):
        result = self.detect("Call me at +91 9876543210")
        self.assertEqual(result.label, "personal")
        self.assertEqual(result.matched_entities[0].kind, "phone")

    def test_detects_email(self):
        result = self.detect("Contact ayan@example.com")
        self.assertEqual(result.label, "personal")
        self.assertEqual(result.matched_entities[0].kind, "email")

    def test_detects_aadhaar(self):
        result = self.detect("ID 2345 6789 0123")
        self.assertEqual(result.label, "sensitive")
        self.assertEqual(result.matched_entities[0].kind, "aadhaar")

    def test_detects_pan(self):
        result = self.detect("PAN ABCDE1234F")
        self.assertEqual(result.label, "sensitive")
        self.assertEqual(result.matched_entities[0].kind, "pan")

    def test_detects_upi_as_financial_sensitive_data(self):
        result = self.detect("Pay me at ayan@okaxis")
        self.assertEqual(result.label, "sensitive")
        self.assertEqual(result.matched_entities[0].kind, "upi_id")

    def test_detects_password_and_api_key(self):
        password = self.detect("password=hunter2-secret")
        api_key = self.detect("sk-" + "a" * 24)
        self.assertEqual(password.label, "sensitive")
        self.assertEqual(password.matched_entities[0].kind, "secret")
        self.assertEqual(api_key.matched_entities[0].kind, "api_key")

    def test_detects_windows_file_path(self):
        result = self.detect(r"Open D:\Users\Ayan\notes.txt")
        self.assertEqual(result.label, "personal")
        self.assertEqual(result.matched_entities[0].kind, "file_path")

    def test_detects_configured_contact_name(self):
        result = self.detect("Ask Ayan Khan to review this.")
        self.assertEqual(result.label, "personal")
        self.assertEqual(result.matched_entities[0].kind, "contact_name")

    def test_public_text_has_no_matches(self):
        result = self.detect("Summarize the history of the telescope.")
        self.assertEqual(result.label, "public")
        self.assertEqual(result.matched_entities, ())


if __name__ == "__main__":
    unittest.main()
