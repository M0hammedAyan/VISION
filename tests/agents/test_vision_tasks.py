import unittest
from unittest.mock import Mock, patch

from vision.dispatch import TaskDispatcher


class VisionTaskExamples(unittest.TestCase):
    def setUp(self):
        self.permission_patch = patch(
            "vision.dispatch.check_permission", return_value=True
        )
        self.permission_patch.start()
        self.addCleanup(self.permission_patch.stop)
        self.dispatcher = TaskDispatcher(Mock(), audit_fn=Mock())

    def test_jarvis_security_scope_examples(self):
        instructions = (
            "Track agent activity",
            "Record an agent failure",
            "Check permissions",
            "Run an injection test",
            "Create a system security report",
        )
        for instruction in instructions:
            with self.subTest(instruction=instruction):
                self.assertEqual(
                    self.dispatcher.choose_agent(instruction),
                    "jarvis",
                )

    def test_friday_research_example(self):
        result = self.dispatcher.dispatch(
            "Research local astronomy clubs", "user_text"
        )
        self.assertEqual(result.from_agent, "friday")

    def test_edith_explanation_example(self):
        result = self.dispatcher.dispatch(
            "Explain how a telescope works", "user_voice"
        )
        self.assertEqual(result.from_agent, "edith")

    def test_dume_organization_example(self):
        result = self.dispatcher.dispatch(
            "Organize this checklist", "user_text"
        )
        self.assertEqual(result.from_agent, "dume")

    def test_u_creative_example(self):
        result = self.dispatcher.dispatch(
            "Design a poster concept", "user_text"
        )
        self.assertEqual(result.from_agent, "u")


if __name__ == "__main__":
    unittest.main()
