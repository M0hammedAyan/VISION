"""Example task routing and dispatch tests for the U creative agent."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vision.control import KillSwitch
from vision.dispatch import TaskDispatcher
from vision.u import UAgent, UOperationDenied


def _fake_png() -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n"
        b"\x00\x00\x00\rIHDR"
        b"\x00\x00\x02\x00\x00\x00\x02\x00"
        b"\x08\x02\x00\x00\x00"
        b"\x00\x00\x00\x00"
    )


def _make_dispatcher(tmp_dir: str, *, http_post=None, local_loader=None):
    from vision.sensitivity import SensitivityDecision

    memory = Mock()
    memory.remember.return_value = "mem-1"
    memory.search_memory.return_value = []

    sensitivity_router = Mock(
        return_value=SensitivityDecision("public", (), "test", "local", False)
    )

    u = UAgent(
        memory,
        audit_fn=Mock(),
        sensitivity_router=sensitivity_router,
        http_post=http_post,
        local_image_loader=local_loader,
    )

    budget = Mock()
    budget.check_agent.return_value = SimpleNamespace(max_time_seconds=120)

    kill = KillSwitch(Path(tmp_dir) / "kill.json", audit_fn=Mock())

    from vision.dume import DumeFileOperations
    root = Path(tmp_dir) / "dume"
    recycle = root / "recycle"
    root.mkdir()
    recycle.mkdir()
    dume_ops = DumeFileOperations(
        authorized_roots=(root,),
        recycle_folder=recycle,
        audit_fn=Mock(),
        sensitivity_router=sensitivity_router,
    )

    agents = {
        "jarvis": Mock(agent_id="jarvis", work_delay_seconds=0),
        "friday": Mock(agent_id="friday", work_delay_seconds=0),
        "edith": Mock(agent_id="edith", work_delay_seconds=0),
        "dume": Mock(agent_id="dume", work_delay_seconds=0),
        "u": u,
    }
    # Stub run_task for non-U agents
    for name in ("jarvis", "friday", "edith", "dume"):
        from vision.dispatch import ResultMessage
        agents[name].run_task = Mock(
            return_value=ResultMessage(
                "tid", name, "vision", "test", "agent", "completed", result="ok"
            )
        )

    return TaskDispatcher(
        memory,
        agents=agents,
        audit_fn=Mock(),
        budget_guard=budget,
        kill_switch=kill,
        dume_file_operations=dume_ops,
    )


class UTaskExamplesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.permission_patch = patch(
            "vision.dispatch.check_permission", return_value=True
        )
        self.permission_patch.start()
        self.addCleanup(self.permission_patch.stop)

    # 1. Poster request routes to U
    def test_make_a_poster_routes_to_u(self):
        from vision.dispatch import TaskDispatcher
        dispatcher = TaskDispatcher(Mock(), audit_fn=Mock())
        self.assertEqual(dispatcher.choose_agent("make a poster"), "u")

    # 2. Image request routes to U
    def test_generate_image_routes_to_u(self):
        from vision.dispatch import TaskDispatcher
        dispatcher = TaskDispatcher(Mock(), audit_fn=Mock())
        self.assertEqual(dispatcher.choose_agent("generate image of a mountain"), "u")

    # 3. Deck request routes to U
    def test_build_deck_routes_to_u(self):
        from vision.dispatch import TaskDispatcher
        dispatcher = TaskDispatcher(Mock(), audit_fn=Mock())
        self.assertEqual(dispatcher.choose_agent("build a 5-slide deck"), "u")

    # 4. Video request routes to U
    def test_video_request_routes_to_u(self):
        from vision.dispatch import TaskDispatcher
        dispatcher = TaskDispatcher(Mock(), audit_fn=Mock())
        self.assertEqual(dispatcher.choose_agent("make a video of a sunset"), "u")

    # 5. Design request routes to U
    def test_design_logo_routes_to_u(self):
        from vision.dispatch import TaskDispatcher
        dispatcher = TaskDispatcher(Mock(), audit_fn=Mock())
        self.assertEqual(dispatcher.choose_agent("design a logo for my project"), "u")

    # 6. Deck dispatch end-to-end (no network)
    def test_deck_dispatch_end_to_end_no_network(self):
        dispatcher = _make_dispatcher(self.tmp.name)
        outline = (
            "Introduction: Welcome\n"
            "Problem: The challenge\n"
            "Solution: Our fix\n"
            "Results: Outcomes\n"
            "Conclusion: Summary"
        )
        limits = {
            "providers": {},
            "audit_path": "../data/audit.jsonl",
            "agents": {"u": {"max_deck_slides": 20}},
        }
        with patch("vision.u.check_permission", return_value=True):
            with patch("vision.u._load_config") as mock_cfg:
                mock_cfg.return_value = ({}, limits)
                with patch("vision.u.PROJECT_ROOT", Path(self.tmp.name)):
                    result = dispatcher.dispatch(
                        f"build a 5-slide deck {outline}", "user_text"
                    )
        self.assertEqual(result.status, "completed")
        self.assertIn("Deck saved", result.result)

    # 7. Video dispatch returns refusal (no provider configured)
    def test_video_dispatch_returns_refusal_message(self):
        dispatcher = _make_dispatcher(self.tmp.name)
        with patch("vision.u.check_permission", return_value=True):
            result = dispatcher.dispatch("make a video of a sunset", "user_text")
        self.assertEqual(result.status, "completed")
        self.assertIn("video", result.result.casefold())

    # 8. Image dispatch with local loader (PRIVATE mode simulation)
    def test_image_dispatch_with_local_loader(self):
        local_called = []

        def fake_loader(prompt):
            local_called.append(prompt)
            return _fake_png()

        dispatcher = _make_dispatcher(self.tmp.name, local_loader=fake_loader)
        cfg = {
            "plan": "free",
            "tile_neurons": 4.80,
            "step_neurons": 9.60,
            "steps": 4,
            "daily_neuron_cap": 10000,
            "neuron_cap_safety_margin": 0.90,
            "provider": "cloudflare_workers_ai",
            "account_id": "acct",
            "model_id": "@cf/test",
            "output_folder": self.tmp.name,
            "sidecar_extension": ".json",
        }
        limits = {
            "providers": {},
            "audit_path": "../data/audit.jsonl",
            "agents": {"u": {}},
        }
        with patch("vision.u.check_permission", return_value=True):
            with patch("vision.u._load_config", return_value=(cfg, limits)):
                # Simulate PRIVATE mode by patching execute to use mode=PRIVATE
                u_agent = dispatcher.agents["u"]
                original_execute = u_agent.execute

                def execute_private(instruction, source, **kwargs):
                    return original_execute(instruction, source, mode="PRIVATE", **kwargs)

                u_agent.execute = execute_private
                result = dispatcher.dispatch("make a poster", "user_text")

        self.assertEqual(result.status, "completed")
        self.assertTrue(local_called)

    # 9. Untrusted source is blocked at dispatch level
    def test_untrusted_source_blocked_by_dispatcher(self):
        from vision.dispatch import DispatchDenied
        dispatcher = _make_dispatcher(self.tmp.name)
        with self.assertRaises(DispatchDenied):
            dispatcher.dispatch("make a poster", "agent")


if __name__ == "__main__":
    unittest.main()
