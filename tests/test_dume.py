import tempfile
import unittest
import ctypes
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vision.control import KillSwitch
from vision.dispatch import TaskDispatcher
from vision.dume import DumeFileOperations


class DumeFileOperationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "authorized"
        self.recycle = self.root / "recycle"
        self.root.mkdir()
        self.recycle.mkdir()
        self.operation_audit = Mock()

    def _dispatcher(self, permission_check=None):
        operations = DumeFileOperations(
            authorized_roots=(self.root,),
            recycle_folder=self.recycle,
            audit_fn=self.operation_audit,
            **(
                {"permission_check": permission_check}
                if permission_check is not None
                else {}
            ),
        )
        budget = Mock()
        budget.check_agent.return_value = SimpleNamespace(max_time_seconds=120)
        return TaskDispatcher(
            Mock(),
            audit_fn=Mock(),
            budget_guard=budget,
            kill_switch=KillSwitch(self.root / "kill.json", audit_fn=Mock()),
            dume_file_operations=operations,
        )

    def _operations(self):
        return self._dispatcher().dume_file_operations

    def test_permanent_delete_denied_or_timed_out_does_not_delete(self):
        for approval in (False, TimeoutError):
            with self.subTest(approval=approval):
                target = self.root / "keep.txt"
                target.write_text("keep", encoding="utf-8")
                dispatcher = self._dispatcher()

                with patch("vision.dispatch.check_permission", return_value=True):
                    with patch(
                        "vision.permissions._read_approval",
                        side_effect=TimeoutError if approval is TimeoutError else None,
                        return_value="no" if approval is False else "",
                    ):
                        with patch("vision.permissions.append_event"):
                            result = dispatcher.dispatch(
                                f'permanently delete "{target}"',
                                requester_source="user_text",
                            )

                self.assertEqual(result.status, "blocked")
                self.assertEqual(target.read_text(encoding="utf-8"), "keep")
                self.assertEqual(
                    self.operation_audit.call_args.kwargs["result"],
                    "blocked",
                )
                self.assertNotIn(str(target), self.operation_audit.call_args.kwargs["reason"])

    def test_permanent_delete_runs_only_after_explicit_approval(self):
        target = self.root / "remove.txt"
        target.write_text("remove", encoding="utf-8")
        dispatcher = self._dispatcher()

        with patch("vision.dispatch.check_permission", return_value=True):
            with patch("vision.permissions._read_approval", return_value="yes"):
                with patch("vision.permissions.append_event"):
                    result = dispatcher.dispatch(
                        f'delete permanently "{target}"',
                        requester_source="user_text",
                    )

        self.assertEqual(result.status, "completed")
        self.assertFalse(target.exists())
        self.assertNotIn(
            str(target),
            self.operation_audit.call_args.kwargs["reason"],
        )

    def test_write_outside_recycle_denied_or_timed_out_does_not_write(self):
        for approval in (False, TimeoutError):
            with self.subTest(approval=approval):
                target = self.root / "outside-recycle.txt"
                target.write_text("original", encoding="utf-8")
                dispatcher = self._dispatcher()

                with patch("vision.dispatch.check_permission", return_value=True):
                    with patch(
                        "vision.permissions._read_approval",
                        side_effect=TimeoutError if approval is TimeoutError else None,
                        return_value="no" if approval is False else "",
                    ):
                        with patch("vision.permissions.append_event"):
                            result = dispatcher.dispatch(
                                f'write to "{target}" :: changed',
                                requester_source="user_text",
                            )

                self.assertEqual(result.status, "blocked")
                self.assertEqual(target.read_text(encoding="utf-8"), "original")
                self.assertEqual(
                    self.operation_audit.call_args.kwargs["result"],
                    "blocked",
                )
                self.assertNotIn("changed", self.operation_audit.call_args.kwargs["reason"])
                self.assertNotIn(str(target), self.operation_audit.call_args.kwargs["reason"])

    def test_write_outside_recycle_runs_only_after_explicit_approval(self):
        target = self.root / "written.txt"
        dispatcher = self._dispatcher()

        with patch("vision.dispatch.check_permission", return_value=True):
            with patch("vision.permissions._read_approval", return_value="yes"):
                with patch("vision.permissions.append_event"):
                    result = dispatcher.dispatch(
                        f'write to "{target}" :: approved content',
                        requester_source="user_text",
                    )

        self.assertEqual(result.status, "completed")
        self.assertEqual(target.read_text(encoding="utf-8"), "approved content")
        event = self.operation_audit.call_args.kwargs
        self.assertEqual(event["agent"], "dume")
        self.assertEqual(event["requested_route"], "local")
        self.assertEqual(event["served_model"], "dume-filesystem")
        self.assertFalse(event["fallback_used"])
        self.assertIn("written.txt", event["reason"])
        self.assertNotIn(str(target), event["reason"])
        self.assertNotIn("approved content", event["reason"])

    def test_write_inside_recycle_uses_logged_permission_without_prompt(self):
        target = self.recycle / "staged.txt"
        dispatcher = self._dispatcher()

        with patch("vision.dispatch.check_permission", return_value=True):
            with patch("vision.permissions._read_approval") as prompt:
                with patch("vision.permissions.append_event"):
                    result = dispatcher.dispatch(
                        f'write to "{target}" :: staged content',
                        requester_source="user_text",
                    )

        self.assertEqual(result.status, "completed")
        self.assertEqual(target.read_text(encoding="utf-8"), "staged content")
        prompt.assert_not_called()

    def test_file_operation_rejects_paths_outside_authorized_roots(self):
        outside = Path(self.directory.name) / "outside.txt"
        permission = Mock(return_value=True)
        dispatcher = self._dispatcher(permission)

        with patch("vision.dispatch.check_permission", return_value=True):
            result = dispatcher.dispatch(
                f'write to "{outside}" :: private content',
                requester_source="user_text",
            )

        self.assertEqual(result.status, "blocked")
        self.assertFalse(outside.exists())
        permission.assert_not_called()
        self.assertNotIn(
            str(outside),
            self.operation_audit.call_args.kwargs["reason"],
        )

    def test_dotdot_escape_is_resolved_before_root_check(self):
        target = self.root / ".." / "outside.txt"
        with self.assertRaises(PermissionError):
            self._operations()._target(str(target), "test")

    def test_symlink_escape_is_resolved_before_root_check(self):
        outside = Path(self.directory.name) / "outside"
        outside.mkdir()
        link = self.root / "escape"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Directory symlinks are unavailable: {type(exc).__name__}")
        with self.assertRaises(PermissionError):
            self._operations()._target(str(link / "notes.txt"), "test")

    def test_junction_escape_is_resolved_before_root_check(self):
        if os.name != "nt":
            self.skipTest("Junction paths are Windows-specific.")
        outside = Path(self.directory.name) / "junction-target"
        outside.mkdir()
        junction = self.root / "junction"
        result = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(junction), str(outside)],
            capture_output=True,
            check=False,
        )
        if result.returncode:
            self.skipTest("Windows could not create a temporary junction.")
        try:
            with self.assertRaises(PermissionError):
                self._operations()._target(str(junction / "notes.txt"), "test")
        finally:
            junction.rmdir()

    def test_unc_paths_are_refused_without_network_access(self):
        with self.assertRaises(PermissionError):
            self._operations()._target(r"\\server\share\notes.txt", "test")

    def test_alternate_data_stream_paths_are_refused(self):
        with self.assertRaises(PermissionError):
            self._operations()._target(str(self.root / "notes.txt:secret"), "test")

    def test_reserved_windows_device_names_are_refused(self):
        for name in ("CON", "NUL", "con.txt", "LPT1.log"):
            with self.subTest(name=name):
                with self.assertRaises(PermissionError):
                    self._operations()._target(str(self.root / name), "test")

    def test_short_name_alias_resolves_before_root_check(self):
        if os.name != "nt":
            self.skipTest("Short Windows path aliases are only available on Windows.")
        buffer = ctypes.create_unicode_buffer(32768)
        short_length = ctypes.windll.kernel32.GetShortPathNameW(
            str(self.root), buffer, len(buffer)
        )
        if not short_length or Path(buffer.value) == self.root:
            self.skipTest("The test volume does not provide 8.3 short names.")
        target = self.root / "notes.txt"
        target.touch()
        resolved = self._operations()._target(
            str(Path(buffer.value) / target.name),
            "test",
        )
        self.assertTrue(resolved.is_relative_to(self.root.resolve()))

    def test_drive_letter_case_does_not_escape_authorized_root(self):
        if os.name != "nt":
            self.skipTest("Drive-letter case behavior is Windows-specific.")
        raw_root = str(self.root.resolve())
        lowercase_drive = raw_root[0].lower() + raw_root[1:]
        resolved = self._operations()._target(
            str(Path(lowercase_drive) / "notes.txt"),
            "test",
        )
        self.assertTrue(resolved.is_relative_to(self.root.resolve()))


if __name__ == "__main__":
    unittest.main()
