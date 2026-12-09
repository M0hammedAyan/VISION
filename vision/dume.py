"""Approval-gated DUM-E file operations."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path
from pathlib import PureWindowsPath
from typing import Callable, Sequence

import yaml

from vision.audit import append_event
from vision.messages import IncomingMessage, MessageSource, is_user_source
from vision.permissions import check_permission
from vision.sensitivity import SensitivityDecision, classify_message, redact_entities

SYSTEM_INFO_PATTERN = re.compile(
    r"^(?:show\s+)?(?:disk\s+space|running\s+apps|running\s+processes)$",
    re.IGNORECASE,
)
AUTOMATION_PATTERN = re.compile(
    r"^(organise downloads|organize downloads|back up\s+(.+)|clean temp(?:orary)?\s+files?)(?:\s+(--dry-run|--execute))?$",
    re.IGNORECASE | re.DOTALL,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "dume.yaml"
LIMITS_PATH = PROJECT_ROOT / "config" / "limits.yaml"
FIND_COPY_PATTERN = re.compile(
    r"^find\s+(.+?)\s+and copy (?:them|it) to a new folder$",
    re.IGNORECASE,
)
FIND_PATTERN = re.compile(r"^(?:find|search for)\s+(.+)$", re.IGNORECASE)
SEARCH_PATTERN = re.compile(
    r"^search\s+(name|type|date|content)\s+(?:for\s+)?(.+)$",
    re.IGNORECASE,
)
PERMANENT_DELETE_PATTERN = re.compile(
    r"^(?:permanently delete|delete permanently)\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)
DELETE_PATTERN = re.compile(r"^delete\s+(.+)$", re.IGNORECASE | re.DOTALL)
UNDO_PATTERN = re.compile(r"^undo delete\s+(.+)$", re.IGNORECASE | re.DOTALL)
TRANSFER_PATTERN = re.compile(
    r"^(copy|move|rename)\s+(.+?)\s+to\s+(.+?)(?:\s+(--dry-run|--execute))?$",
    re.IGNORECASE | re.DOTALL,
)
CREATE_PATTERN = re.compile(
    r"^create\s+(file|folder)\s+(.+?)(?:\s+::\s*(.*))?$",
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
            with LIMITS_PATH.open("r", encoding="utf-8") as limits_file:
                limits = yaml.safe_load(limits_file)
        except (OSError, yaml.YAMLError) as exc:
            raise DumeOperationError("DUM-E configuration could not be read.") from exc
        if not isinstance(config, dict) or not isinstance(limits, dict):
            raise DumeOperationError("DUM-E configuration must be a mapping.")
        roots = config.get("authorized_roots")
        recycle_folder = config.get("recycle_folder")
        agents = limits.get("agents")
        agent_limits = agents.get("dume") if isinstance(agents, dict) else None
        if (
            not isinstance(roots, list)
            or not roots
            or any(not isinstance(root, str) or not root.strip() for root in roots)
            or not isinstance(recycle_folder, str)
            or not recycle_folder.strip()
            or not isinstance(agent_limits, dict)
        ):
            raise DumeOperationError(
                "DUM-E configuration needs roots, recycle folder, and limits."
            )

        def resolve_configured_path(value: str) -> Path:
            path = Path(value)
            return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

        return cls(
            authorized_roots=tuple(resolve_configured_path(root) for root in roots),
            recycle_folder=resolve_configured_path(recycle_folder),
            max_operation_files=agent_limits.get("max_operation_files"),
            max_file_bytes=agent_limits.get("max_file_bytes"),
        )

    def __init__(
        self,
        *,
        authorized_roots: Sequence[Path],
        recycle_folder: Path,
        permission_check: Callable[[str, str], bool] = check_permission,
        audit_fn: Callable = append_event,
        max_operation_files: int = 100,
        max_file_bytes: int = 16777216,
        sensitivity_router: Callable[[IncomingMessage], SensitivityDecision] = classify_message,
    ) -> None:
        self.authorized_roots = tuple(
            Path(root).resolve() for root in authorized_roots
        )
        self.recycle_folder = Path(recycle_folder).resolve()
        if not self.authorized_roots or not self._is_authorized(
            self.recycle_folder
        ):
            raise ValueError("The recycle folder must be inside an authorized root.")
        if (
            isinstance(max_operation_files, bool)
            or not isinstance(max_operation_files, int)
            or max_operation_files < 1
            or isinstance(max_file_bytes, bool)
            or not isinstance(max_file_bytes, int)
            or max_file_bytes < 1
        ):
            raise ValueError("DUM-E file-operation limits must be positive integers.")
        self.permission_check = permission_check
        self.audit_fn = audit_fn
        self.max_operation_files = max_operation_files
        self.max_file_bytes = max_file_bytes
        self.sensitivity_router = sensitivity_router

    def execute(
        self,
        instruction: str,
        source: MessageSource,
        *,
        cancel_event=None,
        timeout_seconds: float = 120,
    ) -> str | None:
        text = instruction.strip()
        find_copy_match = FIND_COPY_PATTERN.fullmatch(text)
        if find_copy_match:
            query = self._search_phrase(find_copy_match.group(1))
            matches = self.search(
                query=query,
                cancel_event=cancel_event,
                timeout_seconds=timeout_seconds,
            )
            if not matches:
                return self._route_result("No matching files were found.")
            destination = self.authorized_roots[0] / self._folder_name(query)
            return self.copy_to_folder(
                matches,
                destination,
                source=source,
                cancel_event=cancel_event,
                timeout_seconds=timeout_seconds,
            )

        find_match = FIND_PATTERN.fullmatch(text)
        if find_match:
            query = self._search_phrase(find_match.group(1))
            matches = self.search(
                query=query,
                cancel_event=cancel_event,
                timeout_seconds=timeout_seconds,
            )
            return self._route_result(self._format_matches(matches))

        search_match = SEARCH_PATTERN.fullmatch(text)
        if search_match:
            kind, value = search_match.groups()
            options = {}
            if kind.casefold() == "name":
                options["query"] = value
            elif kind.casefold() == "type":
                options["file_type"] = value
            elif kind.casefold() == "content":
                options["content"] = value
            else:
                date_match = re.fullmatch(
                    r"(after|before)\s+(\d{4}-\d{2}-\d{2})",
                    value,
                    re.IGNORECASE,
                )
                if not date_match:
                    return self._route_result(
                        "Date search must say `after YYYY-MM-DD` or `before YYYY-MM-DD`."
                    )
                try:
                    boundary = datetime.fromisoformat(
                        date_match.group(2)
                    ).timestamp()
                except ValueError:
                    return self._route_result("Date search needs a valid calendar date.")
                options[
                    "modified_after"
                    if date_match.group(1).casefold() == "after"
                    else "modified_before"
                ] = boundary
            matches = self.search(
                **options,
                cancel_event=cancel_event,
                timeout_seconds=timeout_seconds,
            )
            return self._route_result(self._format_matches(matches))

        delete_match = PERMANENT_DELETE_PATTERN.fullmatch(text)
        if delete_match:
            return self._permanently_delete(
                delete_match.group(1),
                source,
                cancel_event=cancel_event,
            )

        delete_match = DELETE_PATTERN.fullmatch(text)
        if delete_match:
            return self.delete_to_recycle(
                delete_match.group(1),
                source,
                cancel_event=cancel_event,
                timeout_seconds=timeout_seconds,
            )

        undo_match = UNDO_PATTERN.fullmatch(text)
        if undo_match:
            return self.undo_delete(
                undo_match.group(1),
                source,
                cancel_event=cancel_event,
            )

        transfer_match = TRANSFER_PATTERN.fullmatch(text)
        if transfer_match:
            operation, raw_source, raw_destination, flag = transfer_match.groups()
            return self.transfer(
                operation.casefold(),
                (raw_source,),
                raw_destination,
                source=source,
                dry_run=flag == "--dry-run" if flag else None,
                destination_is_folder=operation.casefold() != "rename",
                cancel_event=cancel_event,
                timeout_seconds=timeout_seconds,
            )

        create_match = CREATE_PATTERN.fullmatch(text)
        if create_match:
            kind, raw_path, content = create_match.groups()
            return self.create(
                kind.casefold(),
                raw_path,
                content or "",
                source=source,
                cancel_event=cancel_event,
            )

        write_match = WRITE_PATTERN.fullmatch(text)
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
            path = self._unique_path(path)
            tool = "recycle_write" if self._is_recycle_path(path) else "file_write"
            self._approve("write", tool, cancel_event)
            self._run_file_action(
                "write",
                tool,
                path,
                lambda: self._write(path, content),
            )
            return self._route_result(f"File written: {self._relative_path(path)}")

        system_match = SYSTEM_INFO_PATTERN.fullmatch(text)
        if system_match:
            return self._system_info(text.casefold(), source)

        automation_match = AUTOMATION_PATTERN.fullmatch(text)
        if automation_match:
            return self._automation(
                automation_match,
                source,
                cancel_event=cancel_event,
                timeout_seconds=timeout_seconds,
            )

        return None

    def _permanently_delete(
        self,
        raw_path: str,
        source: MessageSource,
        *,
        cancel_event=None,
    ) -> str:
        self._require_user(source)
        path = self._target(raw_path, "permanent_delete")
        if not path.is_file() or self._is_recycle_path(path):
            self._deny(
                "permanent_delete",
                "Target is not an allowed existing file.",
                "Permanent delete requires an existing file outside the recycle folder.",
            )
        self._approve("permanent_delete", "permanent_delete", cancel_event)
        self._run_file_action(
            "permanent_delete",
            "permanent_delete",
            path,
            lambda: path.unlink(),
        )
        return self._route_result(
            f"File permanently deleted: {self._relative_path(path)}"
        )

    def delete_to_recycle(
        self,
        raw_path: str,
        source: MessageSource,
        *,
        cancel_event=None,
        timeout_seconds: float = 120,
    ) -> str:
        self._require_user(source)
        path = self._target(raw_path, "recycle_delete")
        if path in self.authorized_roots or self._is_recycle_path(path):
            self._deny(
                "recycle_delete",
                "The authorized root and recycle folder cannot be recycled.",
                "DUM-E cannot recycle an authorized root or recycle entry.",
            )
        directories, files = self._tree_items(path, "recycle_delete")
        file_count = len(files)
        if file_count > self.max_operation_files:
            self._deny(
                "recycle_delete",
                "Recycle request exceeded the configured file-count limit.",
                "The recycle request exceeded its configured file-count limit.",
            )
        self._approve("recycle_delete", "recycle_delete", cancel_event)
        transaction_id = uuid.uuid4().hex
        bundle = self.recycle_folder / transaction_id
        payload = bundle / "payload"
        self._audit(
            "recycle_delete",
            "success",
            f"phase=started; files={file_count}",
            action="file_operation_start",
            paths=(path, payload),
            files_count=file_count,
        )
        try:
            bundle.mkdir(parents=True, exist_ok=False)
            shutil.move(str(path), str(payload))
            root_index = next(
                index
                for index, root in enumerate(self.authorized_roots)
                if self._is_within(path, root)
            )
            manifest = {
                "root_index": root_index,
                "original_relative": str(path.relative_to(self.authorized_roots[root_index])),
                "payload": "payload",
            }
            (bundle / "manifest.json").write_text(
                json.dumps(manifest, separators=(",", ":")),
                encoding="utf-8",
            )
        except OSError as exc:
            if payload.exists() and not path.exists():
                try:
                    shutil.move(str(payload), str(path))
                    bundle.rmdir()
                except OSError as rollback_error:
                    self._audit(
                        "recycle_delete",
                        "error",
                        f"phase=rollback_failed; files={file_count}",
                        action="file_operation_error",
                        paths=(path, payload),
                        files_count=file_count,
                    )
                    raise DumeOperationError(
                        "Recycle manifest creation failed and the original could not be restored."
                    ) from rollback_error
            self._audit(
                "recycle_delete",
                "error",
                f"phase=failed; files={file_count}",
                action="file_operation_error",
                paths=(path, payload),
                files_count=file_count,
            )
            raise DumeOperationError(
                "The file could not be moved into the recycle folder."
            ) from exc
        self._audit(
            "recycle_delete",
            "success",
            f"phase=completed; files={file_count}; undo_id={transaction_id}",
            paths=(path, payload, bundle / "manifest.json"),
            files_count=file_count,
        )
        return self._route_result(
            f"Moved to recycle; undo id: {transaction_id}; files={file_count}."
        )

    def undo_delete(
        self,
        transaction_id: str,
        source: MessageSource,
        *,
        cancel_event=None,
    ) -> str:
        self._require_user(source)
        identifier = transaction_id.strip()
        if not re.fullmatch(r"[a-f0-9]{32}", identifier):
            self._deny(
                "recycle_restore",
                "Recycle transaction identifier was invalid.",
                "The recycle undo identifier is invalid.",
            )
        bundle = self._target(
            str(self.recycle_folder / identifier),
            "recycle_restore",
        )
        manifest_path = self._target(
            str(bundle / "manifest.json"),
            "recycle_restore",
        )
        if (
            not self._is_recycle_path(bundle)
            or not self._is_recycle_path(manifest_path)
            or not manifest_path.is_relative_to(bundle)
        ):
            self._deny(
                "recycle_restore",
                "Recycle transaction resolved outside the recycle folder.",
                "The recycle transaction is outside the configured recycle folder.",
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            root_index = manifest["root_index"]
            original_relative = manifest["original_relative"]
            payload_name = manifest["payload"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DumeOperationError("Recycle manifest is missing or invalid.") from exc
        if (
            isinstance(root_index, bool)
            or not isinstance(root_index, int)
            or root_index < 0
            or root_index >= len(self.authorized_roots)
            or not isinstance(original_relative, str)
            or PureWindowsPath(original_relative).is_absolute()
            or ".." in PureWindowsPath(original_relative).parts
            or not isinstance(payload_name, str)
            or payload_name != "payload"
        ):
            self._deny(
                "recycle_restore",
                "Recycle manifest fields were invalid.",
                "The recycle manifest is invalid.",
            )
        path = self._target(
            str(self.authorized_roots[root_index] / original_relative),
            "recycle_restore",
        )
        payload = self._target(str(bundle / payload_name), "recycle_restore")
        if not self._is_recycle_path(payload) or not payload.is_relative_to(bundle):
            self._deny(
                "recycle_restore",
                "Recycle payload resolved outside its transaction folder.",
                "The recycle payload is outside its transaction folder.",
            )
        if path.exists() or not payload.exists():
            self._deny(
                "recycle_restore",
                "Restore destination exists or recycled payload is missing.",
                "DUM-E will not overwrite a restore destination.",
            )
        self._approve("recycle_restore", "recycle_restore", cancel_event)
        self._audit(
            "recycle_restore",
            "success",
            "phase=started; files=1",
            action="file_operation_start",
            paths=(payload, path),
            files_count=1,
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(payload), str(path))
            manifest_path.unlink()
            bundle.rmdir()
        except OSError as exc:
            self._audit(
                "recycle_restore",
                "error",
                "phase=failed; files=1",
                action="file_operation_error",
                paths=(payload, path),
                files_count=1,
            )
            raise DumeOperationError(
                "The recycle item could not be fully restored."
            ) from exc
        self._audit(
            "recycle_restore",
            "success",
            "phase=completed; files=1",
            paths=(payload, path),
            files_count=1,
        )
        return self._route_result(f"Restored: {self._relative_path(path)}")

    def create(
        self,
        kind: str,
        raw_path: str,
        content: str,
        *,
        source: MessageSource,
        cancel_event=None,
    ) -> str:
        self._require_user(source)
        if kind not in {"file", "folder"}:
            raise ValueError("DUM-E can create only files or folders.")
        path = self._unique_path(self._target(raw_path, f"create_{kind}"))
        tool = "recycle_write" if self._is_recycle_path(path) else "file_write"
        self._approve(f"create_{kind}", tool, cancel_event)
        action = (
            (lambda: path.mkdir(parents=True, exist_ok=False))
            if kind == "folder"
            else (lambda: self._write(path, content))
        )
        self._run_file_action(f"create_{kind}", tool, path, action)
        return self._route_result(
            f"Created {kind}: {self._relative_path(path)}"
        )

    def search(
        self,
        *,
        query: str = "",
        file_type: str | None = None,
        modified_after: float | None = None,
        modified_before: float | None = None,
        content: str | None = None,
        cancel_event=None,
        timeout_seconds: float = 120,
    ) -> list[Path]:
        if not self.permission_check("dume", "file_read"):
            self._deny("search", "File-read permission was denied.", "File search was denied.")
        if (
            not query.strip()
            and not file_type
            and not content
            and modified_after is None
            and modified_before is None
        ):
            raise ValueError("File search needs a name, type, or content filter.")
        terms = tuple(term for term in query.casefold().split() if term)
        extension = file_type.casefold() if file_type else None
        if extension and not extension.startswith("."):
            extension = "." + extension
        started = time.monotonic()
        results: list[Path] = []
        skipped_large = 0
        for root in self.authorized_roots:
            if not root.is_dir():
                raise DumeOperationError("An authorized search root is unavailable.")
            for path in self._walk_files(root):
                self._check_runtime(cancel_event, started, timeout_seconds, "search")
                try:
                    resolved = path.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if not self._is_authorized(resolved) or self._is_recycle_path(resolved):
                    continue
                if terms and not all(term in path.name.casefold() for term in terms):
                    continue
                if extension and path.suffix.casefold() != extension:
                    continue
                try:
                    stat = path.stat()
                except OSError as exc:
                    raise DumeOperationError("A file could not be inspected locally.") from exc
                if modified_after is not None and stat.st_mtime < modified_after:
                    continue
                if modified_before is not None and stat.st_mtime > modified_before:
                    continue
                if content is not None:
                    if stat.st_size > self.max_file_bytes:
                        skipped_large += 1
                        continue
                    try:
                        if content.casefold() not in path.read_text(
                            encoding="utf-8"
                        ).casefold():
                            continue
                    except (OSError, UnicodeDecodeError) as exc:
                        raise DumeOperationError(
                            "A file could not be searched locally."
                        ) from exc
                results.append(resolved)
                if len(results) > self.max_operation_files:
                    self._deny(
                        "search",
                        "Search result cap exceeded; no file contents were returned.",
                        "File search exceeded the configured result limit.",
                    )
        self._audit(
            "search",
            "success",
            f"files={len(results)}; skipped_large={skipped_large}; content_local_only=true",
        )
        return results

    def copy_to_folder(
        self,
        sources: Sequence[Path],
        destination: Path,
        *,
        source: MessageSource,
        cancel_event=None,
        timeout_seconds: float = 120,
    ) -> str:
        return self.transfer(
            "copy",
            tuple(sources),
            str(destination),
            source=source,
            destination_is_folder=True,
            cancel_event=cancel_event,
            timeout_seconds=timeout_seconds,
        )

    def _walk_files(self, root: Path):
        def raise_walk_error(error: OSError) -> None:
            raise DumeOperationError("An authorized folder could not be searched.") from error

        for directory, subdirectories, filenames in os.walk(
            root,
            followlinks=False,
            onerror=raise_walk_error,
        ):
            parent = Path(directory)
            subdirectories[:] = [
                name
                for name in subdirectories
                if not (parent / name).is_symlink()
            ]
            for name in filenames:
                yield parent / name

    def _check_runtime(
        self,
        cancel_event,
        started: float,
        timeout_seconds: float,
        operation: str,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            self._deny(
                operation,
                "VISION stopped before the operation completed.",
                "The operation was stopped by VISION's kill switch.",
            )
        if time.monotonic() - started > timeout_seconds:
            self._deny(
                operation,
                "Configured operation time limit was reached.",
                "The file operation exceeded its configured time limit.",
            )

    def _route_result(self, text: str) -> str:
        decision = self.sensitivity_router(IncomingMessage(text, "external"))
        if decision.fail_closed or decision.label == "sensitive":
            self._audit(
                "result_sensitivity",
                "blocked",
                "File-operation result was withheld by the sensitivity router.",
                action="sensitivity_check",
            )
            return "DUM-E withheld the result because sensitivity checks did not clear it."
        if decision.matched_entities:
            self._audit(
                "result_sensitivity",
                "success",
                "Personal values in the file-operation result were redacted.",
                action="sensitivity_check",
            )
            return redact_entities(text, decision.matched_entities).text
        self._audit(
            "result_sensitivity",
            "success",
            "Result passed sensitivity check; no entities matched.",
            action="sensitivity_check",
        )
        return text

    @staticmethod
    def _search_phrase(value: str) -> str:
        ignored = {"a", "an", "find", "for", "my", "please", "the"}
        return " ".join(
            term for term in value.casefold().split() if term not in ignored
        )

    @staticmethod
    def _folder_name(value: str) -> str:
        name = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
        return name or "found-files"

    def _format_matches(self, matches: Sequence[Path]) -> str:
        if not matches:
            return "No matching files were found."
        paths = "\n".join(f"- {self._relative_path(path)}" for path in matches)
        return f"Found {len(matches)} file(s):\n{paths}"

    def transfer(
        self,
        operation: str,
        sources: Sequence[Path | str],
        destination: Path | str,
        *,
        source: MessageSource,
        dry_run: bool | None = None,
        destination_is_folder: bool = False,
        cancel_event=None,
        timeout_seconds: float = 120,
    ) -> str:
        self._require_user(source)
        if operation not in {"copy", "move", "rename"}:
            raise ValueError("Unsupported DUM-E transfer operation.")
        if not self.permission_check("dume", "file_read"):
            self._deny(
                operation,
                "File-read permission was denied while preparing the operation.",
                "DUM-E could not inspect the requested file operation.",
            )
        source_paths = tuple(
            self._target(str(path), operation) for path in sources
        )
        if not source_paths or len(set(source_paths)) != len(source_paths):
            raise ValueError("A transfer needs unique source paths.")
        if operation == "rename" and len(source_paths) != 1:
            raise ValueError("Rename accepts exactly one source path.")
        destination_path = self._target(str(destination), operation)
        folder_destination = (
            destination_is_folder
            or destination_path.is_dir()
            or len(source_paths) > 1
        )
        changes: list[tuple[Path, Path, bool]] = []
        source_directories: list[Path] = []
        file_count = 0
        reserved: set[str] = set()
        for source_path in source_paths:
            directories, files = self._tree_items(source_path, operation)
            file_count += len(files)
            if file_count > self.max_operation_files:
                self._deny(
                    operation,
                    "The transfer exceeded the configured file-count limit.",
                    "The file operation exceeded its configured file-count limit.",
                )
            target_root = (
                destination_path / source_path.name
                if folder_destination
                else destination_path
            )
            target_root = self._unique_path(target_root, reserved)
            reserved.add(os.path.normcase(str(target_root)))
            if source_path.is_dir() and (
                target_root == source_path
                or source_path in target_root.parents
            ):
                self._deny(
                    operation,
                    "A folder cannot be transferred into itself.",
                    "A folder cannot be copied or moved inside itself.",
                )
            source_directories.extend(directories)
            if source_path.is_dir():
                changes.extend(
                    (
                        directory,
                        target_root / directory.relative_to(source_path),
                        True,
                    )
                    for directory in directories
                )
            changes.extend(
                (
                    file_path,
                    target_root / file_path.relative_to(source_path)
                    if source_path.is_dir()
                    else target_root,
                    False,
                )
                for file_path in files
            )
        changes.sort(key=lambda item: (not item[2], len(item[0].parts)))
        use_dry_run = file_count > 5 if dry_run is None else dry_run
        plan = "\n".join(
            f"- {operation} {self._relative_path(old)} -> "
            f"{self._relative_path(new)}"
            for old, new, _is_directory in changes
        )
        if use_dry_run:
            self._audit(
                operation,
                "success",
                f"phase=dry-run; files={file_count}; changes={len(changes)}",
                action="file_operation_dry_run",
                paths=[new for _old, new, _is_directory in changes],
                files_count=file_count,
            )
            return self._route_result(
                f"Dry run: {operation}; files={file_count}; "
                f"changes={len(changes)}.\n{plan}"
            )

        tool = "file_write"
        self._approve(operation, tool, cancel_event)
        started = time.monotonic()
        destinations = [new for _old, new, _is_directory in changes]
        self._audit(
            operation,
            "success",
            f"phase=started; files={file_count}; changes={len(changes)}",
            action="file_operation_start",
            paths=destinations,
            files_count=file_count,
        )
        try:
            for old_path, new_path, is_directory in changes:
                self._check_runtime(
                    cancel_event,
                    started,
                    timeout_seconds,
                    operation,
                )
                if is_directory:
                    new_path.mkdir(parents=True, exist_ok=True)
                    continue
                new_path.parent.mkdir(parents=True, exist_ok=True)
                if operation == "move":
                    old_path.rename(new_path)
                else:
                    with old_path.open("rb") as source_file:
                        with new_path.open("xb") as destination_file:
                            while chunk := source_file.read(1024 * 1024):
                                self._check_runtime(
                                    cancel_event,
                                    started,
                                    timeout_seconds,
                                    operation,
                                )
                                destination_file.write(chunk)
                    shutil.copystat(old_path, new_path)
            if operation == "move":
                for directory in sorted(
                    source_directories,
                    key=lambda path: len(path.parts),
                    reverse=True,
                ):
                    if directory.exists() and not any(directory.iterdir()):
                        directory.rmdir()
        except DumeOperationDenied:
            self._audit(
                operation,
                "blocked",
                f"phase=stopped; files={file_count}; changes={len(changes)}",
                action="file_operation_error",
                paths=destinations,
                files_count=file_count,
            )
            raise
        except OSError as exc:
            self._audit(
                operation,
                "error",
                f"phase=failed; files={file_count}; changes={len(changes)}",
                action="file_operation_error",
                paths=destinations,
                files_count=file_count,
            )
            raise DumeOperationError(
                "The approved file operation failed; inspect the authorized destination."
            ) from exc
        self._audit(
            operation,
            "success",
            f"phase=completed; files={file_count}; changes={len(changes)}",
            paths=destinations,
            files_count=file_count,
        )
        return self._route_result(
            f"{operation.title()} complete; files={file_count}; "
            f"changes={len(changes)}.\n{plan}"
        )

    def _tree_items(
        self,
        source: Path,
        operation: str,
    ) -> tuple[list[Path], list[Path]]:
        if source.is_file():
            return [], [source]
        if not source.is_dir():
            self._deny(
                operation,
                "A transfer source was not an existing file or folder.",
                "A transfer source must be an existing file or folder.",
            )
        directories = [source]
        files: list[Path] = []

        def raise_walk_error(error: OSError) -> None:
            raise DumeOperationError("A transfer source could not be inspected.") from error

        for current, subdirectories, filenames in os.walk(
            source,
            followlinks=False,
            onerror=raise_walk_error,
        ):
            parent = Path(current)
            if any((parent / name).is_symlink() for name in subdirectories + filenames):
                self._deny(
                    operation,
                    "Symbolic links inside a transfer source are not followed.",
                    "DUM-E refuses folders containing symbolic links.",
                )
            directories.extend(parent / name for name in subdirectories)
            files.extend(parent / name for name in filenames)
        if any(not self._is_authorized(path.resolve()) for path in directories + files):
            self._deny(
                operation,
                "A transfer source resolves outside authorized roots.",
                "A transfer source resolves outside configured authorized roots.",
            )
        directories.sort(key=lambda path: len(path.parts))
        files.sort()
        return directories, files

    @staticmethod
    def _unique_path(path: Path, reserved: set[str] | None = None) -> Path:
        blocked = reserved or set()
        candidate = path
        copy_number = 1
        while candidate.exists() or os.path.normcase(str(candidate)) in blocked:
            suffix = path.suffix
            stem = path.name[: -len(suffix)] if suffix else path.name
            candidate = path.with_name(f"{stem} (copy {copy_number}){suffix}")
            copy_number += 1
        return candidate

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
        return any(self._is_within(path, root) for root in self.authorized_roots)

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            candidate = os.path.normcase(os.path.abspath(str(path)))
            normalized_root = os.path.normcase(os.path.abspath(str(root)))
            return os.path.commonpath((candidate, normalized_root)) == normalized_root
        except ValueError:
            return False

    def _is_recycle_path(self, path: Path) -> bool:
        return self._is_within(path, self.recycle_folder)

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
            f"tool={tool}; phase=started",
            action="file_operation_start",
            paths=(path,),
            files_count=1,
        )
        try:
            action()
        except DumeOperationDenied:
            self._audit(
                operation,
                "blocked",
                f"tool={tool}; phase=stopped",
                action="file_operation_error",
                paths=(path,),
                files_count=1,
            )
            raise
        except OSError as exc:
            self._audit(
                operation,
                "error",
                f"tool={tool}; phase=failed",
                action="file_operation_error",
                paths=(path,),
                files_count=1,
            )
            raise DumeOperationError(
                "The approved file operation failed."
            ) from exc
        self._audit(
            operation,
            "success",
            f"tool={tool}; phase=completed",
            paths=(path,),
            files_count=1,
        )

    def _system_info(self, normalized: str, source: MessageSource) -> str:
        self._require_user(source)
        if not self.permission_check("dume", "system_info"):
            self._deny(
                "system_info",
                "System-info permission was denied.",
                "System info was denied.",
            )
        if "disk" in normalized:
            lines = []
            seen: set[str] = set()
            for root in self.authorized_roots:
                drive = Path(root).anchor
                if drive in seen:
                    continue
                seen.add(drive)
                try:
                    usage = shutil.disk_usage(root)
                    lines.append(
                        f"{drive}: {usage.free // (1024**3)} GB free of "
                        f"{usage.total // (1024**3)} GB"
                    )
                except OSError as exc:
                    raise DumeOperationError("Disk usage could not be read.") from exc
            result = "Disk space:\n" + "\n".join(lines)
        else:
            try:
                output = subprocess.run(
                    ["tasklist", "/fo", "csv", "/nh"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise DumeOperationError("Running processes could not be listed.") from exc
            names: list[str] = []
            for line in output.stdout.splitlines():
                parts = line.split(",")
                if parts:
                    names.append(parts[0].strip('"'))
            result = "Running processes (\u2264100):\n" + "\n".join(names[:100])
        self._audit("system_info", "success", f"query={normalized}")
        return self._route_result(result)

    def _automation(
        self,
        match: re.Match,
        source: MessageSource,
        *,
        cancel_event=None,
        timeout_seconds: float = 120,
    ) -> str:
        self._require_user(source)
        if not self.permission_check("dume", "automation"):
            self._deny(
                "automation",
                "Automation permission was denied.",
                "Automation was denied.",
            )
        command = match.group(1).casefold()
        flag = (match.lastgroup and match.group(match.lastindex or 0) or "").casefold()
        dry_run = flag != "--execute"

        if "organis" in command or "organiz" in command:
            return self._organise_downloads(dry_run, source, cancel_event, timeout_seconds)
        if "back up" in command or "backup" in command:
            raw_target = match.group(2) or ""
            return self._backup_folder(
                raw_target.strip(), dry_run, source, cancel_event, timeout_seconds
            )
        return self._clean_temp(dry_run, source, cancel_event, timeout_seconds)

    def _organise_downloads(self, dry_run, source, cancel_event, timeout_seconds) -> str:
        downloads = Path.home() / "Downloads"
        if not downloads.is_dir():
            return self._route_result("Downloads folder not found.")
        ext_map = {
            ".pdf": "Documents", ".doc": "Documents", ".docx": "Documents",
            ".txt": "Documents", ".md": "Documents",
            ".jpg": "Images", ".jpeg": "Images", ".png": "Images", ".gif": "Images",
            ".mp4": "Videos", ".mkv": "Videos", ".avi": "Videos",
            ".mp3": "Audio", ".wav": "Audio", ".flac": "Audio",
            ".zip": "Archives", ".tar": "Archives", ".gz": "Archives", ".7z": "Archives",
        }
        plan: list[tuple[Path, Path]] = []
        for item in downloads.iterdir():
            if item.is_file() and not item.name.startswith("."):
                subfolder = ext_map.get(item.suffix.casefold(), "Other")
                dest = downloads / subfolder / item.name
                if dest != item:
                    plan.append((item, dest))
        if not plan:
            return self._route_result("Downloads folder is already organised.")
        summary = "\n".join(f"- {s.name} -> {d.parent.name}/" for s, d in plan)
        if dry_run:
            self._audit("automation", "success", f"phase=dry-run; files={len(plan)}")
            return self._route_result(
                f"Dry run: organise downloads; {len(plan)} file(s) would move.\n{summary}"
            )
        for src, dst in plan:
            dst.parent.mkdir(exist_ok=True)
            if not dst.exists():
                src.rename(dst)
        self._audit("automation", "success", f"phase=completed; files={len(plan)}")
        return self._route_result(f"Organised {len(plan)} file(s) in Downloads.")

    def _backup_folder(
        self, raw_target: str, dry_run: bool, source: MessageSource,
        cancel_event, timeout_seconds
    ) -> str:
        if not raw_target:
            return self._route_result("Specify a folder to back up.")
        src_path = self._target(raw_target, "backup")
        if not src_path.is_dir():
            return self._route_result("Backup source is not an existing folder.")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest = self.authorized_roots[0] / f"{src_path.name}-backup-{stamp}"
        return self.transfer(
            "copy",
            (src_path,),
            str(dest),
            source=source,
            dry_run=dry_run,
            destination_is_folder=False,
            cancel_event=cancel_event,
            timeout_seconds=timeout_seconds,
        )

    def _clean_temp(
        self, dry_run: bool, source: MessageSource, cancel_event, timeout_seconds
    ) -> str:
        import tempfile
        temp_dir = Path(tempfile.gettempdir())
        candidates: list[Path] = []
        for item in temp_dir.iterdir():
            if item.is_file():
                try:
                    age = time.time() - item.stat().st_mtime
                except OSError:
                    continue
                if age > 86400:  # older than 1 day
                    candidates.append(item)
        if not candidates:
            return self._route_result("No stale temp files found.")
        summary = f"{len(candidates)} stale temp file(s) found."
        if dry_run:
            self._audit("automation", "success", f"phase=dry-run; files={len(candidates)}")
            return self._route_result(f"Dry run: clean temp; {summary}")
        removed = 0
        for item in candidates:
            try:
                item.unlink()
                removed += 1
            except OSError:
                pass
        self._audit("automation", "success", f"phase=completed; files={removed}")
        return self._route_result(f"Removed {removed} stale temp file(s).")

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
        with path.open("x", encoding="utf-8") as file:
            file.write(content)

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
        paths: Sequence[Path] = (),
        files_count: int = 0,
    ) -> None:
        entries = tuple(paths) if paths else (None,)
        for path in entries:
            detail = (
                f"; files={files_count}; path={self._relative_path(path)}"
                if path is not None
                else f"; files={files_count}"
            )
            self.audit_fn(
                agent="dume",
                action=action,
                route="local",
                model="dume-filesystem",
                result=result,
                reason=f"operation={operation}; {reason}{detail}",
                requested_route="local",
                served_model="dume-filesystem",
                fallback_used=False,
            )
