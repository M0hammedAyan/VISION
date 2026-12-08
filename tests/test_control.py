import json
import tempfile
import time
import unittest
from pathlib import Path
from threading import Thread
from unittest.mock import ANY, Mock, patch

from vision.agent import VisionAgent, run_chat
from vision.control import KillSwitch
from vision.dispatch import StubAgent, TaskDispatcher
from vision.messages import IncomingMessage
from vision.mode import ModeController
from vision.sensitivity import SensitivityDecision


def completion(text="Local reply"):
    return {"choices": [{"message": {"content": text}}]}


class KillSwitchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.state_path = Path(self.directory.name) / "vision_kill.json"
        self.audit = Mock()
        self.kill_switch = KillSwitch(self.state_path, audit_fn=self.audit)

    def test_user_stop_persists_and_only_user_can_resume(self):
        self.kill_switch.register_operation("call-1", "model call for vision")
        blocked = self.kill_switch.handle_message(
            IncomingMessage("Vision, stop everything", "external")
        )
        self.assertFalse(blocked.handled)
        self.assertFalse(self.kill_switch.is_stopped)

        stopped = self.kill_switch.handle_message(
            IncomingMessage("Vision, stop everything", "user_voice")
        )
        self.assertTrue(stopped.handled)
        self.assertIn("model call for vision", stopped.response)
        self.assertTrue(self.kill_switch.is_stopped)
        self.assertEqual(json.loads(self.state_path.read_text())["stopped"], True)
        repeated_stop = self.kill_switch.handle_message(
            IncomingMessage("stop everything", "user_text")
        )
        self.assertIn("model call for vision", repeated_stop.response)

        reloaded = KillSwitch(self.state_path, audit_fn=self.audit)
        self.assertTrue(reloaded.is_stopped)
        reloaded.handle_message(IncomingMessage("resume", "agent"))
        self.assertTrue(reloaded.is_stopped)
        self.assertTrue(reloaded.handle_message(
            IncomingMessage("resume", "user_text")
        ).handled)
        self.assertFalse(reloaded.is_stopped)
        self.assertEqual(json.loads(self.state_path.read_text())["stopped"], False)

    def test_resume_waits_until_cancellation_finishes(self):
        self.kill_switch.register_operation("call-1", "model call for vision")
        self.kill_switch.stop("user_text")
        reply = self.kill_switch.handle_message(
            IncomingMessage("resume", "user_text")
        )
        self.assertIn("still stopping", reply.response)
        self.assertTrue(self.kill_switch.is_stopped)

        self.kill_switch.unregister_operation("call-1")
        resumed = self.kill_switch.handle_message(
            IncomingMessage("resume", "user_text")
        )
        self.assertIn("running again", resumed.response)
        self.assertFalse(self.kill_switch.is_stopped)

    def test_stopped_dispatch_cancels_running_stub_and_blocks_new_work(self):
        memory = Mock()
        agents = {
            agent_id: StubAgent(
                agent_id,
                memory,
                work_delay_seconds=1 if agent_id == "jarvis" else 0,
            )
            for agent_id in ("jarvis", "friday", "edith", "dume", "u", "ultron")
        }
        dispatcher_audit = Mock()
        dispatcher = TaskDispatcher(
            memory,
            agents=agents,
            audit_fn=dispatcher_audit,
            kill_switch=self.kill_switch,
        )
        result_holder = []
        with patch("vision.dispatch.check_permission", return_value=True):
            worker = Thread(
                target=lambda: result_holder.append(
                    dispatcher.dispatch_to("jarvis", "Plan a task", "user_text")
                )
            )
            worker.start()
            deadline = time.monotonic() + 2
            while not self.kill_switch.active_operations() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(self.kill_switch.active_operations())
            stopped = self.kill_switch.stop("user_text")
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())

            blocked = dispatcher.dispatch_to("jarvis", "Plan another task", "user_text")
            self.kill_switch.resume("user_text")
            resumed = dispatcher.dispatch_to("jarvis", "Plan after resume", "user_text")

        self.assertEqual(result_holder[0].status, "cancelled")
        self.assertTrue(
            any(
                "task " in call.kwargs["reason"]
                for call in self.audit.call_args_list
                if call.kwargs["result"] == "success"
            )
        )
        self.assertEqual(blocked.status, "blocked")
        self.assertEqual(resumed.status, "completed")
        self.assertIsNotNone(stopped)

    def test_agent_stop_and_resume_commands_are_user_only(self):
        memory = Mock()
        model_call = Mock(return_value=completion())
        classifier = Mock(
            return_value=SensitivityDecision("public", (), "test", "local", False)
        )
        agent = VisionAgent(
            memory,
            model_call=model_call,
            mode_controller=ModeController(
                Path(self.directory.name) / "session.json"
            ),
            sensitivity_classifier=classifier,
            kill_switch=self.kill_switch,
        )
        with patch("vision.agent.append_event"):
            external = agent.handle_message(
                IncomingMessage("Vision, stop everything", "external")
            )
            stopped = agent.handle_message(
                IncomingMessage("Vision, stop everything", "user_text")
            )
            blocked = agent.handle_message(
                IncomingMessage("Do work", "user_text")
            )
            resumed = agent.handle_message(IncomingMessage("resume", "user_text"))

        self.assertFalse(external.text.startswith("Stopped:"))
        self.assertIn("Nothing will restart until", stopped.text)
        self.assertIn("VISION is stopped", blocked.text)
        self.assertIn("running again", resumed.text)
        self.assertEqual(model_call.call_count, 1)

    def test_interactive_loop_starts_and_stops_windows_hotkey_listener(self):
        memory = Mock()
        agent = VisionAgent(
            memory,
            model_call=Mock(return_value=completion()),
            mode_controller=ModeController(
                Path(self.directory.name) / "session.json"
            ),
            sensitivity_classifier=Mock(
                return_value=SensitivityDecision("public", (), "test", "local", False)
            ),
            kill_switch=self.kill_switch,
        )
        with patch("vision.agent.os.name", "nt"):
            with patch("vision.hotkey.KillHotkeyListener") as listener_class:
                run_chat(
                    input_fn=lambda _prompt: "/exit",
                    output_fn=lambda _text: None,
                    agent=agent,
                )

        listener_class.assert_called_once_with(self.kill_switch, ANY)
        listener_class.return_value.start.assert_called_once()
        listener_class.return_value.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
