import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import yaml

from vision.audit import AuditVerification, append_event
from vision.budget import BudgetError, BudgetExceededError, BudgetGuard


class BudgetGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config_path = self.root / "limits.yaml"
        self.audit_path = self.root / "audit.jsonl"
        self.model_config_path = self.root / "config.yaml"
        self.now = datetime.now(timezone.utc)
        self.write_config(cloud_cap=1.0, local_cap=0.0)
        self.write_model_config()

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
                    "default_output_tokens": 60,
                    "input_cost_per_million_tokens_usd": 1.0,
                    "output_cost_per_million_tokens_usd": 1.0,
                },
                "ollama": {
                    "routes": ["local"],
                    "free_routes": ["local"],
                    "monthly_cap_usd": local_cap,
                    "max_input_tokens": 100,
                    "max_output_tokens": 20,
                    "input_cost_per_million_tokens_usd": 0.0,
                    "output_cost_per_million_tokens_usd": 0.0,
                },
            },
            "agents": {
                "vision": {
                    "max_input_tokens": 100,
                    "max_time_seconds": 60,
                    "monthly_cost_cap_usd": 0.1,
                }
            },
        }
        self.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def write_model_config(self, cloud_model="openrouter/example:free"):
        config = {
            "model_list": [
                {
                    "model_name": "cloud",
                    "litellm_params": {"model": cloud_model},
                },
                {
                    "model_name": "local",
                    "litellm_params": {"model": "ollama_chat/example"},
                },
            ]
        }
        self.model_config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def guard(self):
        return BudgetGuard(
            self.config_path,
            model_config_path=self.model_config_path,
        )

    def write_event(self, route, cost):
        append_event(
            agent="vision",
            action="llm_completion",
            route=route,
            model=route,
            cost=cost,
            result="success",
            reason="budget test",
            requested_route=route,
            served_model=route,
            fallback_used=False,
            path=self.audit_path,
        )

    def test_refuses_cloud_call_when_cap_is_zero(self):
        self.write_config(cloud_cap=0.0, local_cap=0.0)
        with self.assertRaisesRegex(BudgetExceededError, "explicit free-route entry"):
            self.guard().check("cloud", self.now)

    def test_refuses_nonlocal_route_with_missing_or_zero_price_limits(self):
        invalid_limits = (
            ("monthly_cap_usd", 0.0),
            ("input_cost_per_million_tokens_usd", 0.0),
            ("output_cost_per_million_tokens_usd", 0.0),
            ("monthly_cap_usd", None),
            ("input_cost_per_million_tokens_usd", None),
            ("output_cost_per_million_tokens_usd", None),
        )
        for field, value in invalid_limits:
            with self.subTest(field=field, value=value):
                self.write_config(cloud_cap=1.0, local_cap=0.0)
                config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
                settings = config["providers"]["openrouter"]
                if value is None:
                    settings.pop(field)
                else:
                    settings[field] = value
                self.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

                with self.assertRaisesRegex(BudgetExceededError, "Non-local route"):
                    self.guard().check("cloud", self.now)

    def test_explicit_free_nonlocal_route_allows_zero_cost_and_cap(self):
        self.write_config(cloud_cap=0.0, local_cap=0.0)
        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        settings = config["providers"]["openrouter"]
        settings["free_routes"] = ["cloud"]
        settings["input_cost_per_million_tokens_usd"] = 0.0
        settings["output_cost_per_million_tokens_usd"] = 0.0
        self.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

        allowance = self.guard().check("cloud", self.now)

        self.assertEqual(allowance.cap_usd, 0)
        self.assertEqual(allowance.reserved_usd, 0)

    def test_explicit_free_route_rejects_paid_model_in_gateway_config(self):
        self.write_config(cloud_cap=0.0, local_cap=0.0)
        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        settings = config["providers"]["openrouter"]
        settings["free_routes"] = ["cloud"]
        settings["input_cost_per_million_tokens_usd"] = 0.0
        settings["output_cost_per_million_tokens_usd"] = 0.0
        self.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        self.write_model_config(cloud_model="openrouter/example-paid")

        with self.assertRaisesRegex(BudgetExceededError, "non-free model in config.yaml"):
            self.guard().check("cloud", self.now)

    def test_output_budget_uses_default_and_bounds_retry_reservation(self):
        guard = self.guard()

        default = guard.check("cloud", self.now)
        retry = guard.check("cloud", self.now, output_tokens=90)

        self.assertEqual(default.max_output_tokens, 60)
        self.assertEqual(retry.max_output_tokens, 90)
        self.assertEqual(retry.reserved_usd, default.reserved_usd + Decimal("0.00003"))
        with self.assertRaisesRegex(BudgetError, "must be between"):
            guard.check("cloud", self.now, output_tokens=101)

    def test_counts_current_month_spend_and_allows_local_zero_cost(self):
        self.write_event("cloud", 0.999)
        with self.assertRaises(BudgetExceededError):
            self.guard().check("cloud", self.now)
        self.assertEqual(
            self.guard().check("local", self.now).reserved_usd,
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
            allowance = self.guard().check("cloud", self.now)
        self.assertEqual(allowance.spent_usd, 0)

    def test_malformed_audit_fails_closed(self):
        self.audit_path.write_text("{bad json}\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "failed closed"):
            self.guard().check("cloud", self.now)

    def test_agent_caps_cover_input_duration_and_monthly_cost(self):
        guard = self.guard()
        allowance = guard.check_agent(
            "vision",
            50,
            estimated_time_seconds=30,
            estimated_cost_usd=0.02,
            now=self.now,
        )
        self.assertEqual(allowance.max_input_tokens, 100)
        self.assertEqual(allowance.max_time_seconds, 60)

        with self.assertRaisesRegex(BudgetExceededError, "input"):
            guard.check_agent("vision", 101, now=self.now)
        with self.assertRaisesRegex(BudgetExceededError, "seconds"):
            guard.check_agent(
                "vision",
                10,
                estimated_time_seconds=61,
                now=self.now,
            )

        self.write_event("cloud", 0.1)
        with self.assertRaisesRegex(BudgetExceededError, "monthly cost cap"):
            guard.check_agent(
                "vision",
                10,
                estimated_cost_usd=0.01,
                now=self.now,
            )

    def test_agent_cost_check_fails_closed_on_invalid_audit(self):
        self.audit_path.write_text("{bad json}\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "failed closed"):
            self.guard().check_agent("vision", 1, now=self.now)


if __name__ == "__main__":
    unittest.main()
