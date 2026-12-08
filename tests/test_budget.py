import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import yaml

from vision.audit import AuditVerification, append_event
from vision.budget import BudgetExceededError, BudgetGuard


class BudgetGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config_path = self.root / "limits.yaml"
        self.audit_path = self.root / "audit.jsonl"
        self.now = datetime.now(timezone.utc)
        self.write_config(cloud_cap=1.0, local_cap=0.0)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_config(self, cloud_cap, local_cap):
        config = {
            "audit_path": "audit.jsonl",
            "providers": {
                "openrouter": {
                    "routes": ["cloud"],
                    "monthly_cap_usd": cloud_cap,
                    "max_input_tokens": 1000,
                    "max_output_tokens": 100,
                    "input_cost_per_million_tokens_usd": 1.0,
                    "output_cost_per_million_tokens_usd": 1.0,
                },
                "ollama": {
                    "routes": ["local"],
                    "monthly_cap_usd": local_cap,
                    "max_input_tokens": 100,
                    "max_output_tokens": 20,
                    "input_cost_per_million_tokens_usd": 0.0,
                    "output_cost_per_million_tokens_usd": 0.0,
                },
            },
        }
        self.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def write_event(self, route, cost):
        append_event(
            agent="vision",
            action="llm_completion",
            route=route,
            model=route,
            cost=cost,
            result="success",
            reason="budget test",
            path=self.audit_path,
        )

    def test_refuses_cloud_call_when_cap_is_zero(self):
        self.write_config(cloud_cap=0.0, local_cap=0.0)
        with self.assertRaises(BudgetExceededError):
            BudgetGuard(self.config_path).check("cloud", self.now)

    def test_counts_current_month_spend_and_allows_local_zero_cost(self):
        self.write_event("cloud", 0.999)
        with self.assertRaises(BudgetExceededError):
            BudgetGuard(self.config_path).check("cloud", self.now)
        self.assertEqual(
            BudgetGuard(self.config_path).check("local", self.now).reserved_usd,
            0,
        )

    def test_ignores_previous_month_spend(self):
        previous_month = self.now.replace(day=1) - timedelta(days=1)
        event = {
            "time": previous_month.isoformat(),
            "route": "cloud",
            "cost": 1.0,
        }
        with patch(
            "vision.budget.read_verified_events",
            return_value=([event], AuditVerification(valid=True, records=1)),
        ):
            allowance = BudgetGuard(self.config_path).check("cloud", self.now)
        self.assertEqual(allowance.spent_usd, 0)

    def test_malformed_audit_fails_closed(self):
        self.audit_path.write_text("{bad json}\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "failed closed"):
            BudgetGuard(self.config_path).check("cloud", self.now)


if __name__ == "__main__":
    unittest.main()
