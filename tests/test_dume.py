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
from vision.sensitivity import SensitivityDecision


class DumeFileOperationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "authorized"
        self.recycle = self.root / "recycle"
        self.root.mkdir()
        self.recycle.mkdir()
        self.operation_audit = Mock()
        self.sensitivity_router = Mock(
            return_value=SensitivityDecision("public", (), "test", "local", False)
        )

    def _dispatcher(self, permission_check=None):
        operations = DumeFileOperations(
            authorized_roots=(self.root,),
            recycle_folder=self.recycle,
            audit_fn=self.operation_audit,
            sensitivity_router=self.sensitivity_router,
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
        # Find the file_operation event by action name, not by position.
        all_calls = [c.kwargs for c in self.operation_audit.call_args_list]
        # _run_file_action emits action="file_operation_start" then action="file_operation"
        # (default) for the completed event.
        file_op_calls = [
            c for c in all_calls
            if c.get("action") == "file_operation"
        ]
        self.assertTrue(file_op_calls, "Expected at least one file_operation audit event")
        event = file_op_calls[-1]  # last file_operation (completed) event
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


class DumeSensitivityAuditTests(unittest.TestCase):
    """Every routed request must produce a sensitivity_check audit record."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "authorized"
        self.recycle = self.root / "recycle"
        self.root.mkdir()
        self.recycle.mkdir()
        self.audit_calls = []

    def _ops(self, sensitivity_router=None):
        from vision.sensitivity import SensitivityDecision
        router = sensitivity_router or Mock(
            return_value=SensitivityDecision("public", (), "test", "local", False)
        )
        return DumeFileOperations(
            authorized_roots=(self.root,),
            recycle_folder=self.recycle,
            audit_fn=lambda **kw: self.audit_calls.append(kw),
            sensitivity_router=router,
            permission_check=Mock(return_value=True),
        )

    def _sensitivity_events(self):
        return [c for c in self.audit_calls if c.get("action") == "file_operation"
                and "result_sensitivity" in c.get("reason", "")]

    def test_clean_pass_produces_sensitivity_check_record(self):
        ops = self._ops()
        target = self.root / "notes.txt"
        target.write_text("hello", encoding="utf-8")
        with patch("vision.permissions._read_approval", return_value="yes"):
            with patch("vision.permissions.append_event"):
                ops.execute(f'write to "{target}" :: new', "user_text")
        sensitivity_calls = [
            c for c in self.audit_calls
            if c.get("action") == "sensitivity_check"
        ]
        self.assertTrue(
            sensitivity_calls,
            "Expected a sensitivity_check audit record even on a clean pass",
        )
        self.assertEqual(sensitivity_calls[-1]["result"], "success")

    def test_find_produces_sensitivity_check_record(self):
        ops = self._ops()
        (self.root / "report.txt").write_text("data", encoding="utf-8")
        ops.execute("find report.txt", "user_text")
        sensitivity_calls = [
            c for c in self.audit_calls
            if c.get("action") == "sensitivity_check"
        ]
        self.assertTrue(sensitivity_calls)

    def test_blocked_result_produces_sensitivity_check_record(self):
        from vision.sensitivity import SensitivityDecision
        blocked_router = Mock(
            return_value=SensitivityDecision("sensitive", (), "test", "local", False)
        )
        ops = self._ops(sensitivity_router=blocked_router)
        (self.root / "secret.txt").write_text("data", encoding="utf-8")
        result = ops.execute("find secret.txt", "user_text")
        self.assertIn("withheld", result)
        sensitivity_calls = [
            c for c in self.audit_calls
            if c.get("action") == "sensitivity_check"
        ]
        self.assertTrue(sensitivity_calls)
        self.assertEqual(sensitivity_calls[-1]["result"], "blocked")


class DumeUndoDeleteTests(unittest.TestCase):
    """Undo restores a file from the recycle manifest."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "authorized"
        self.recycle = self.root / "recycle"
        self.root.mkdir()
        self.recycle.mkdir()

    def _ops(self):
        from vision.sensitivity import SensitivityDecision
        return DumeFileOperations(
            authorized_roots=(self.root,),
            recycle_folder=self.recycle,
            audit_fn=Mock(),
            sensitivity_router=Mock(
                return_value=SensitivityDecision("public", (), "test", "local", False)
            ),
            permission_check=Mock(return_value=True),
        )

    def test_undo_restores_file_from_manifest(self):
        ops = self._ops()
        target = self.root / "restore-me.txt"
        target.write_text("original content", encoding="utf-8")

        # Recycle the file
        result = ops.execute(f'delete "{target}"', "user_text")
        self.assertFalse(target.exists())
        # Extract undo_id from result
        import re
        match = re.search(r"undo id: ([a-f0-9]{32})", result)
        self.assertIsNotNone(match, f"No undo id in result: {result!r}")
        undo_id = match.group(1)

        # Undo the delete
        undo_result = ops.execute(f"undo delete {undo_id}", "user_text")
        self.assertTrue(target.exists())
        self.assertEqual(target.read_text(encoding="utf-8"), "original content")
        self.assertIn("Restored", undo_result)

    def test_undo_invalid_id_is_denied(self):
        from vision.dume import DumeOperationDenied
        ops = self._ops()
        with self.assertRaises(DumeOperationDenied):
            ops.execute("undo delete not-a-valid-id", "user_text")

    def test_undo_nonexistent_transaction_raises(self):
        from vision.dume import DumeOperationDenied, DumeOperationError
        ops = self._ops()
        fake_id = "a" * 32
        with self.assertRaises((DumeOperationDenied, DumeOperationError)):
            ops.execute(f"undo delete {fake_id}", "user_text")


class DumeDryRunTests(unittest.TestCase):
    """Transfer of more than 5 files defaults to dry-run."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "authorized"
        self.recycle = self.root / "recycle"
        self.root.mkdir()
        self.recycle.mkdir()

    def _ops(self):
        from vision.sensitivity import SensitivityDecision
        return DumeFileOperations(
            authorized_roots=(self.root,),
            recycle_folder=self.recycle,
            audit_fn=Mock(),
            sensitivity_router=Mock(
                return_value=SensitivityDecision("public", (), "test", "local", False)
            ),
            permission_check=Mock(return_value=True),
        )

    def test_more_than_five_files_defaults_to_dry_run(self):
        ops = self._ops()
        src = self.root / "src"
        src.mkdir()
        for i in range(6):
            (src / f"file{i}.txt").write_text(f"content {i}", encoding="utf-8")
        dst = self.root / "dst"
        # No --dry-run or --execute flag → dry_run=None → defaults to True when >5 files
        result = ops.transfer(
            "copy",
            (src,),
            str(dst),
            source="user_text",
            dry_run=None,
            destination_is_folder=False,
        )
        self.assertIn("Dry run", result)
        self.assertFalse(dst.exists())

    def test_five_or_fewer_files_executes_without_dry_run(self):
        ops = self._ops()
        src = self.root / "src5"
        src.mkdir()
        for i in range(5):
            (src / f"file{i}.txt").write_text(f"content {i}", encoding="utf-8")
        dst = self.root / "dst5"
        with patch("vision.permissions._read_approval", return_value="yes"):
            with patch("vision.permissions.append_event"):
                result = ops.transfer(
                    "copy",
                    (src,),
                    str(dst),
                    source="user_text",
                    dry_run=None,
                    destination_is_folder=False,
                )
        self.assertIn("complete", result.casefold())
        self.assertTrue(dst.exists())


class DumeAuditPrivacyTests(unittest.TestCase):
    """File contents must never appear in audit records."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "authorized"
        self.recycle = self.root / "recycle"
        self.root.mkdir()
        self.recycle.mkdir()
        self.audit_calls = []

    def _ops(self):
        from vision.sensitivity import SensitivityDecision
        return DumeFileOperations(
            authorized_roots=(self.root,),
            recycle_folder=self.recycle,
            audit_fn=lambda **kw: self.audit_calls.append(kw),
            sensitivity_router=Mock(
                return_value=SensitivityDecision("public", (), "test", "local", False)
            ),
            permission_check=Mock(return_value=True),
        )

    def test_write_content_never_appears_in_audit_reason(self):
        ops = self._ops()
        target = self.root / "private.txt"
        secret_content = "TOP SECRET CONTENT 12345"
        with patch("vision.permissions._read_approval", return_value="yes"):
            with patch("vision.permissions.append_event"):
                ops.execute(f'write to "{target}" :: {secret_content}', "user_text")
        for call in self.audit_calls:
            self.assertNotIn(secret_content, call.get("reason", ""))

    def test_content_search_term_never_appears_in_audit_reason(self):
        ops = self._ops()
        target = self.root / "doc.txt"
        target.write_text("confidential phrase here", encoding="utf-8")
        ops.execute("search content for confidential phrase here", "user_text")
        for call in self.audit_calls:
            self.assertNotIn("confidential phrase here", call.get("reason", ""))


class DumeContentSearchSensitivityTests(unittest.TestCase):
    """Content-search results pass through the sensitivity router."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "authorized"
        self.recycle = self.root / "recycle"
        self.root.mkdir()
        self.recycle.mkdir()

    def test_content_search_result_passes_through_sensitivity_router(self):
        from vision.sensitivity import SensitivityDecision
        router = Mock(
            return_value=SensitivityDecision("public", (), "test", "local", False)
        )
        ops = DumeFileOperations(
            authorized_roots=(self.root,),
            recycle_folder=self.recycle,
            audit_fn=Mock(),
            sensitivity_router=router,
            permission_check=Mock(return_value=True),
        )
        (self.root / "notes.txt").write_text("hello world", encoding="utf-8")
        ops.execute("search content for hello", "user_text")
        # sensitivity_router must have been called at least once (for _route_result)
        self.assertTrue(router.called)

    def test_sensitive_content_search_result_is_withheld(self):
        from vision.sensitivity import SensitivityDecision
        blocked_router = Mock(
            return_value=SensitivityDecision("sensitive", (), "test", "local", False)
        )
        ops = DumeFileOperations(
            authorized_roots=(self.root,),
            recycle_folder=self.recycle,
            audit_fn=Mock(),
            sensitivity_router=blocked_router,
            permission_check=Mock(return_value=True),
        )
        (self.root / "notes.txt").write_text("hello world", encoding="utf-8")
        result = ops.execute("search content for hello", "user_text")
        self.assertIn("withheld", result)


if __name__ == "__main__":
    unittest.main()
