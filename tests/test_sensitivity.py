import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vision.budget import BudgetExceededError
from vision.messages import IncomingMessage
from vision.sensitivity import (
    classify_message,
    detect_sensitive_entities,
    redact_entities,
)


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

    def test_redaction_handles_repeated_values_and_placeholder_collisions(self):
        original = "PHONE_1: call +91 9876543210 or +91 9876543210"
        entities = self.detect(original).matched_entities
        redacted = redact_entities(original, entities)
        self.assertIn("PHONE_2", redacted.text)
        self.assertNotIn("+91 9876543210", redacted.text)
        self.assertEqual(
            redacted.restore(redacted.text),
            original,
        )

    def test_detects_configured_contact_name(self):
        result = self.detect("Ask Ayan Khan to review this.")
        self.assertEqual(result.label, "personal")
        self.assertEqual(result.matched_entities[0].kind, "contact_name")

    def test_public_text_has_no_matches(self):
        result = self.detect("Summarize the history of the telescope.")
        self.assertEqual(result.label, "public")
        self.assertEqual(result.matched_entities, ())

    def test_classifier_uses_local_route_and_audits_without_input_text(self):
        classifier = Mock(
            return_value={"choices": [{"message": {"content": "public"}}]}
        )
        text = "Explain how telescopes work."
        with patch("vision.sensitivity.append_event") as audit:
            decision = classify_message(
                IncomingMessage(text, "user_text"),
                contacts_path=self.contacts_path,
                classifier_call=classifier,
            )
        self.assertEqual(decision.label, "public")
        self.assertEqual(classifier.call_args.args[0], "local")
        self.assertEqual(audit.call_args.kwargs["action"], "sensitivity_check")
        self.assertNotIn(text, audit.call_args.kwargs["reason"])

    def test_rules_skip_classifier_and_do_not_audit_entity_values(self):
        classifier = Mock()
        phone = "+91 9876543210"
        with patch("vision.sensitivity.append_event") as audit:
            decision = classify_message(
                IncomingMessage(f"Call me at {phone}", "user_text"),
                contacts_path=self.contacts_path,
                classifier_call=classifier,
            )
        self.assertEqual(decision.label, "personal")
        self.assertFalse(decision.classifier_used)
        classifier.assert_not_called()
        self.assertNotIn(phone, audit.call_args.kwargs["reason"])

    def test_uncertain_classifier_fails_closed_to_sensitive_and_local(self):
        classifier = Mock(
            return_value={"choices": [{"message": {"content": "uncertain"}}]}
        )
        with patch("vision.sensitivity.append_event") as audit:
            decision = classify_message(
                IncomingMessage("Some ambiguous text", "user_text"),
                contacts_path=self.contacts_path,
                classifier_call=classifier,
            )
        self.assertEqual(decision.label, "sensitive")
        self.assertTrue(decision.fail_closed)
        self.assertEqual(decision.route, "local")
        self.assertEqual(audit.call_args.kwargs["result"], "blocked")

    def test_empty_classifier_content_is_unsure_and_fails_closed(self):
        classifier = Mock(
            return_value={"choices": [{"message": {"content": ""}}]}
        )
        with patch("vision.sensitivity.append_event") as audit:
            decision = classify_message(
                IncomingMessage("An ambiguous request", "user_text"),
                contacts_path=self.contacts_path,
                classifier_call=classifier,
            )

        self.assertEqual(decision.label, "sensitive")
        self.assertEqual(decision.route, "local")
        self.assertTrue(decision.fail_closed)
        self.assertEqual(audit.call_args.kwargs["result"], "blocked")

    def test_reasoning_only_classifier_content_is_unsure_and_fails_closed(self):
        classifier = Mock(
            return_value={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning_content": "This looks public.",
                        }
                    }
                ]
            }
        )
        with patch("vision.sensitivity.append_event") as audit:
            decision = classify_message(
                IncomingMessage("Another ambiguous request", "user_text"),
                contacts_path=self.contacts_path,
                classifier_call=classifier,
            )

        self.assertEqual(decision.label, "sensitive")
        self.assertEqual(decision.route, "local")
        self.assertTrue(decision.fail_closed)
        self.assertEqual(audit.call_args.kwargs["result"], "blocked")

    def test_classifier_budget_error_fails_closed_without_crashing(self):
        classifier = Mock(
            side_effect=BudgetExceededError("input text must not be logged")
        )
        with patch("vision.sensitivity.append_event") as audit:
            decision = classify_message(
                IncomingMessage("An ambiguous request", "user_text"),
                contacts_path=self.contacts_path,
                classifier_call=classifier,
            )

        self.assertEqual(decision.label, "sensitive")
        self.assertEqual(decision.route, "local")
        self.assertTrue(decision.fail_closed)
        self.assertEqual(audit.call_args.kwargs["result"], "error")
        self.assertNotIn(
            "input text must not be logged",
            audit.call_args.kwargs["reason"],
        )

    def test_classifier_timeout_fails_closed_to_local(self):
        classifier = Mock(side_effect=TimeoutError)
        with patch("vision.sensitivity.append_event") as audit:
            decision = classify_message(
                IncomingMessage("An unrecognized request", "user_voice"),
                contacts_path=self.contacts_path,
                classifier_call=classifier,
            )
        self.assertTrue(decision.fail_closed)
        self.assertEqual(decision.label, "sensitive")
        self.assertEqual(audit.call_args.kwargs["result"], "error")

    def test_missing_rules_config_fails_closed_without_model_call(self):
        missing_path = self.contacts_path.parent / "missing.yaml"
        classifier = Mock()
        with patch("vision.sensitivity.append_event"):
            decision = classify_message(
                IncomingMessage("Unknown text", "user_text"),
                contacts_path=missing_path,
                classifier_call=classifier,
            )
        self.assertTrue(decision.fail_closed)
        self.assertEqual(decision.label, "sensitive")
        classifier.assert_not_called()


if __name__ == "__main__":
    unittest.main()
