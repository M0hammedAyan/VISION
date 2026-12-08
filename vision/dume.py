"""Approval-gated DUM-E file operations."""

from __future__ import annotations

import os
import re
from pathlib import Path
from pathlib import PureWindowsPath
from typing import Callable, Sequence

import yaml

from vision.audit import append_event
from vision.messages import MessageSource, is_user_source
from vision.permissions import check_permission

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "dume.yaml"
PERMANENT_DELETE_PATTERN = re.compile(
    r"^(?:permanently delete|delete permanently)\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)
RESERVED_WINDOWS_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
WRITE_PATTERN = re.compile(
    r"^write to\s+(.+?)\s+::\s*(.*)$",
    re.IGNORECASE | re.DOTALL,
)


class DumeOperationDenied(PermissionError):
    """Raised when a DUM-E file operation is not authorized."""


class DumeOperationError(RuntimeError):
    """Raised when an authorized DUM-E file operation fails."""


class DumeFileOperations:
    """Run file operations only inside authorized roots and with approval."""

    @classmethod
    def from_config(cls) -> DumeFileOperations:
        try:
            with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
                config = yaml.safe_load(config_file)
        except (OSError, yaml.YAMLError) as exc:
            raise DumeOperationError("DUM-E file configuration could not be read.") from exc
        if not isinstance(config, dict):
            raise DumeOperationError("DUM-E file configuration must be a mapping.")
        roots = config.get("authorized_roots")
        recycle_folder = config.get("recycle_folder")
        if (
            not isinstance(roots, list)
            or not roots
            or any(not isinstance(root, str) or not root.strip() for root in roots)
            or not isinstance(recycle_folder, str)
            or not recycle_folder.strip()
        ):
            raise DumeOperationError(
                "DUM-E configuration needs authorized_roots and recycle_folder."
            )

        def resolve_configured_path(value: str) -> Path:
            path = Path(value)
            return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

        return cls(
            authorized_roots=tuple(resolve_configured_path(root) for root in roots),
            recycle_folder=resolve_configured_path(recycle_folder),
        )

    def __init__(
        self,
        *,
        authorized_roots: Sequence[Path],
        recycle_folder: Path,
        permission_check: Callable[[str, str], bool] = check_permission,
        audit_fn: Callable = append_event,
    ) -> None:
        self.authorized_roots = tuple(
            Path(root).resolve() for root in authorized_roots
        )
        self.recycle_folder = Path(recycle_folder).resolve()
        if not self.authorized_roots or not self._is_authorized(
            self.recycle_folder
        ):
            raise ValueError("The recycle folder must be inside an authorized root.")
        self.permission_check = permission_check
        self.audit_fn = audit_fn

    def execute(
        self,
        instruction: str,
        source: MessageSource,
        *,
        cancel_event=None,
    ) -> str | None:
        delete_match = PERMANENT_DELETE_PATTERN.fullmatch(instruction.strip())
        if delete_match:
            self._require_user(source)
            path = self._target(delete_match.group(1), "permanent_delete")
            if not path.is_file():
                self._deny(
                    "permanent_delete",
                    "Target is not an existing file; no path was recorded.",
                    "Permanent delete requires an existing file.",
                )
            self._approve("permanent_delete", "permanent_delete", cancel_event)
            self._run_file_action(
                "permanent_delete",
                "permanent_delete",
                path,
                lambda: path.unlink(),
            )
            return "File permanently deleted."

        write_match = WRITE_PATTERN.fullmatch(instruction.strip())
        if write_match:
            self._require_user(source)
            path = self._target(write_match.group(1), "write")
            content = write_match.group(2)
            if path.exists() and not path.is_file():
                self._deny(
                    "write",
                    "Target is not a file; path omitted.",
                    "Write target must be a file.",
                )
            tool = "recycle_write" if self._is_recycle_path(path) else "file_write"
            self._approve("write", tool, cancel_event)
            self._run_file_action(
                "write",
                tool,
                path,
                lambda: self._write(path, content),
            )
            return "File written."
        return None

    def _target(self, raw_path: str, operation: str) -> Path:
        value = raw_path.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        windows_path = PureWindowsPath(value)
        components = windows_path.parts
        unsafe_component = any(
            component
            not in {
                windows_path.drive,
                windows_path.root,
                windows_path.anchor,
            }
            and (
                ":" in component
                or component.rstrip(" .") != component
                or component.split(".", 1)[0].upper() in RESERVED_WINDOWS_NAMES
            )
            for component in components
        )
        if (
            not value
            or value.startswith(("\\\\?\\", "\\\\.\\"))
            or windows_path.drive.startswith("\\\\")
            or (windows_path.drive and not windows_path.is_absolute())
            or unsafe_component
        ):
            self._deny(
                operation,
                "Target uses an unsupported Windows path form; path omitted.",
                "File target uses an unsupported or reserved Windows path.",
            )
        try:
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = self.authorized_roots[0] / candidate
            path = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            self._audit(
                operation,
                "error",
                "Target could not be resolved; path omitted.",
            )
            raise DumeOperationError(
                "The file target could not be resolved."
            ) from exc
        if not self._is_authorized(path):
            self._deny(
                operation,
                "Target is outside authorized roots; path omitted.",
                "File target is outside configured authorized roots.",
            )
        return path

    def _is_authorized(self, path: Path) -> bool:
        for root in self.authorized_roots:
            try:
                candidate = os.path.normcase(os.path.abspath(str(path)))
                normalized_root = os.path.normcase(os.path.abspath(str(root)))
                if os.path.commonpath((candidate, normalized_root)) == normalized_root:
                    return True
            except ValueError:
                continue
        return False

    def _is_recycle_path(self, path: Path) -> bool:
        try:
            path.relative_to(self.recycle_folder)
            return True
        except ValueError:
            return False

    def _require_user(self, source: MessageSource) -> None:
        if not is_user_source(source):
            self._deny(
                "file_operation",
                f"Blocked untrusted source={source}; no path was recorded.",
                "File operations can only be initiated by the user.",
            )

    def _approve(self, operation: str, tool: str, cancel_event) -> None:
        try:
            approved = self.permission_check("dume", tool)
        except TimeoutError:
            self._deny(
                operation,
                "Approval timed out; operation was not run.",
                "Approval timed out; the file operation was not run.",
            )
        if not approved:
            self._deny(
                operation,
                "Approval was denied or unavailable; operation was not run.",
                "Approval was denied or unavailable; the file operation was not run.",
            )
        if cancel_event is not None and cancel_event.is_set():
            self._deny(
                operation,
                "VISION stopped before the file operation ran.",
                "VISION stopped before the file operation ran.",
            )

    def _run_file_action(
        self,
        operation: str,
        tool: str,
        path: Path,
        action: Callable[[], None],
    ) -> None:
        self._audit(
            operation,
            "success",
            f"tool={tool}; phase=started; files=1; path={self._relative_path(path)}",
            action="file_operation_start",
        )
        try:
            action()
        except OSError as exc:
            self._audit(
                operation,
                "error",
                f"tool={tool}; file operation failed; path and contents omitted.",
            )
            raise DumeOperationError(
                "The approved file operation failed."
            ) from exc
        self._audit(
            operation,
            "success",
            f"tool={tool}; phase=completed; files=1; path={self._relative_path(path)}",
        )

    def _relative_path(self, path: Path) -> str:
        for root in self.authorized_roots:
            try:
                return str(path.relative_to(root))
            except ValueError:
                continue
        raise DumeOperationError("File audit path is outside authorized roots.")

    @staticmethod
    def _write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def _deny(self, operation: str, reason: str, message: str) -> None:
        self._audit(operation, "blocked", reason)
        raise DumeOperationDenied(message)

    def _audit(
        self,
        operation: str,
        result: str,
        reason: str,
        *,
        action: str = "file_operation",
    ) -> None:
        self.audit_fn(
            agent="dume",
            action=action,
            route="local",
            model="dume-filesystem",
            result=result,
            reason=f"operation={operation}; {reason}",
            requested_route="local",
            served_model="dume-filesystem",
            fallback_used=False,
        )
