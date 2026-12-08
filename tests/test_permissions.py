from pathlib import Path
import unittest
from unittest.mock import call, patch

import yaml
from vision.constants import AGENT_IDS
from vision.permissions import check_permission, permission_tier


class PermissionTests(unittest.TestCase):
    def test_permission_map_covers_all_agents_and_unknown_tools_require_approval(self):
        self.assertEqual(
            permission_tier("vision", "tool_not_configured"),
            "approval",
        )
        self.assertEqual(permission_tier("unknown_agent", "anything"), "approval")
        for agent in AGENT_IDS:
            self.assertIn(permission_tier(agent, "llm_completion"), {"auto", "logged"})
            self.assertEqual(permission_tier(agent, "agent_dispatch"), "logged")

    def test_automatic_and_logged_actions_are_allowed_and_audited(self):
        with patch("vision.permissions.append_event") as audit:
            self.assertTrue(check_permission("vision", "stt"))
            self.assertTrue(check_permission("vision", "llm_completion"))
            self.assertTrue(check_permission("vision", "agent_dispatch"))
        self.assertEqual(audit.call_count, 3)
        self.assertEqual(audit.call_args.kwargs["action"], "permission_check")
        self.assertEqual(audit.call_args.kwargs["result"], "success")

    def test_approval_action_requires_yes_and_denial_is_audited(self):
        with patch("vision.permissions._read_approval", return_value="no"):
            with patch("vision.permissions.append_event") as audit:
                self.assertFalse(check_permission("vision", "tool_not_configured"))
        self.assertEqual(audit.call_args.kwargs["result"], "blocked")
        self.assertIn("tier 'approval'", audit.call_args.kwargs["reason"])

    def test_approval_prompt_allows_explicit_confirmation(self):
        with patch("vision.permissions._read_approval", return_value="yes"):
            with patch("vision.permissions.append_event") as audit:
                self.assertTrue(check_permission("jarvis", "shell_exec"))
        self.assertEqual(audit.call_args.kwargs["result"], "success")
        self.assertIn("User approved", audit.call_args.kwargs["reason"])

    def test_approval_prompt_timeout_is_denied_and_audited(self):
        with patch(
            "vision.permissions._read_approval",
            side_effect=TimeoutError,
        ):
            with patch("vision.permissions.append_event") as audit:
                self.assertFalse(check_permission("dume", "permanent_delete"))

        self.assertEqual(audit.call_args.kwargs["result"], "blocked")
        self.assertIn("Approval prompt timed out", audit.call_args.kwargs["reason"])

    def test_every_configured_approval_tool_prompts(self):
        config_path = Path(__file__).parents[1] / "config" / "permissions.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        approval_actions = [
            (agent, tool)
            for agent, tools in config["agents"].items()
            for tool, tier in tools.items()
            if tier == "approval"
        ]
        with patch("vision.permissions._read_approval", return_value="no") as prompt:
            with patch("vision.permissions.append_event"):
                for agent, tool in approval_actions:
                    self.assertFalse(check_permission(agent, tool))

        self.assertEqual(
            prompt.call_args_list,
            [
                call(f"Allow {agent} to run {tool}? [y/N]: ")
                for agent, tool in approval_actions
            ],
        )


if __name__ == "__main__":
    unittest.main()
