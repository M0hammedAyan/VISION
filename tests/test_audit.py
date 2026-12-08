import json
import tempfile
import unittest
from pathlib import Path

from vision.audit import (
    GENESIS_HASH,
    MODEL_CALL_FIELDS,
    RECORD_FIELDS,
    AuditError,
    append_event,
    verify_audit,
)


class AuditLogTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "audit.jsonl"

    def tearDown(self):
        self.temp_dir.cleanup()

    def append(self, reason="test"):
        return append_event(
            agent="vision",
            action="llm_completion",
            route="local",
            model="local",
            tokens_in=5,
            tokens_out=3,
            cost=0.0,
            result="success",
            reason=reason,
            requested_route="local",
            served_model="local",
            fallback_used=False,
            path=self.path,
        )

    def test_appends_required_fields_and_chains_hashes(self):
        first = self.append()
        second = self.append("second")
        self.assertEqual(set(first), RECORD_FIELDS | MODEL_CALL_FIELDS)
        self.assertEqual(first["previous_hash"], GENESIS_HASH)
        self.assertEqual(second["previous_hash"], first["hash"])
        self.assertTrue(verify_audit(self.path).valid)
        self.assertEqual(verify_audit(self.path).records, 2)

    def test_model_call_records_require_complete_route_metadata(self):
        with self.assertRaisesRegex(AuditError, "require route metadata"):
            append_event(
                agent="vision",
                action="llm_completion",
                route="local",
                model="local",
                result="success",
                path=self.path,
            )

    def test_fallback_used_must_be_boolean(self):
        with self.assertRaisesRegex(AuditError, "must be a boolean"):
            append_event(
                agent="vision",
                action="llm_completion",
                route="local",
                model="local",
                result="success",
                requested_route="cloud",
                served_model="local",
                fallback_used=1,
                path=self.path,
            )

    def test_manual_edit_is_detected_and_further_append_is_refused(self):
        self.append()
        record = json.loads(self.path.read_text(encoding="utf-8"))
        record["reason"] = "manually changed"
        self.path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        verification = verify_audit(self.path)
        self.assertFalse(verification.valid)
        self.assertIn("Hash mismatch", verification.error)
        with self.assertRaises(AuditError):
            self.append("must not append")

    def test_sensitive_reason_values_are_redacted(self):
        record = self.append("provider returned sk-12345678901234567890")
        self.assertNotIn("sk-12345678901234567890", record["reason"])
        self.assertIn("[REDACTED]", record["reason"])

    def test_empty_log_is_valid(self):
        self.assertTrue(verify_audit(self.path).valid)
        self.assertEqual(verify_audit(self.path).records, 0)


if __name__ == "__main__":
    unittest.main()
