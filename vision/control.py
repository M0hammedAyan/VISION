"""Persistent, source-gated global kill switch."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock

from vision.audit import append_event
from vision.messages import IncomingMessage, is_user_source

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE_PATH = PROJECT_ROOT / "data" / "vision_kill.json"


class KillSwitchError(RuntimeError):
    """Raised when kill-switch state cannot be safely persisted or loaded."""


@dataclass(frozen=True)
class KillSwitchDecision:
    handled: bool
    response: str | None = None


class KillSwitch:
    """Persist stopped state and signal active operations to cancel."""

    def __init__(
        self,
        state_path: Path | str = DEFAULT_STATE_PATH,
        *,
        audit_fn=append_event,
    ) -> None:
        self.state_path = Path(state_path)
        self.audit_fn = audit_fn
        self._lock = RLock()
        self.event = Event()
        self._running: dict[str, str] = {}
        self._last_stopped: tuple[str, ...] = ()
        self._stopped = self._load_stopped()
        if self._stopped:
            self.event.set()

    @property
    def is_stopped(self) -> bool:
        with self._lock:
            return self._stopped or self.event.is_set()

    @property
    def last_stopped(self) -> tuple[str, ...]:
        with self._lock:
            return self._last_stopped

    def active_operations(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._running.values())

    def register_operation(self, operation_id: str, label: str) -> bool:
        if not operation_id.strip() or not label.strip():
            raise ValueError("Operation ID and label must be non-empty.")
        with self._lock:
            if self._stopped or self.event.is_set():
                return False
            self._running[operation_id] = label
            return True

    def unregister_operation(self, operation_id: str) -> None:
        with self._lock:
            self._running.pop(operation_id, None)
            if not self._stopped and not self._running:
                self.event.clear()

    def stop(self, source: str, *, trigger: str = "command") -> tuple[str, ...] | None:
        if not is_user_source(source):
            self._audit(
                result="blocked",
                reason=f"Blocked kill-switch attempt from source={source}.",
            )
            return None
        with self._lock:
            was_stopped = self._stopped or self.event.is_set()
            active = tuple(self._running.values())
            if not was_stopped:
                self._save_stopped(True)
                self._stopped = True
                self.event.set()
                self._last_stopped = active
            else:
                active = self._last_stopped
        running = ", ".join(active) if active else "none"
        self._audit(
            result="success",
            reason=f"trigger={trigger}; stopped operations={running}.",
        )
        return active

    def resume(self, source: str) -> bool:
        if not is_user_source(source):
            self._audit(
                result="blocked",
                reason=f"Blocked kill-switch resume from source={source}.",
            )
            return False
        with self._lock:
            was_stopped = self._stopped or self.event.is_set()
            if self._running:
                running = ", ".join(self._running.values())
                self._audit(
                    result="blocked",
                    reason=f"Resume deferred while operations are cancelling: {running}.",
                )
                return False
            if was_stopped:
                self._save_stopped(False)
                self._stopped = False
                self.event.clear()
        self._audit(
            result="success",
            reason="User resumed VISION." if was_stopped else "VISION was already running.",
        )
        return was_stopped

    def handle_message(self, message: IncomingMessage) -> KillSwitchDecision:
        normalized = message.content.casefold().strip()
        normalized = re.sub(r"^vision[\s,:-]+", "", normalized)
        normalized = re.sub(r"[.!?]+$", "", normalized).strip()
        if is_user_source(message.source):
            if normalized == "stop everything":
                stopped = self.stop(message.source)
                if stopped is None:
                    raise KillSwitchError("User kill-switch command was not accepted.")
                return KillSwitchDecision(True, self.stop_response(stopped))
            if normalized == "resume":
                was_stopped = self.resume(message.source)
                response = (
                    "VISION is running again."
                    if was_stopped
                    else (
                        "VISION is still stopping; say or type `resume` again shortly."
                        if self.is_stopped
                        else "VISION is already running."
                    )
                )
                return KillSwitchDecision(True, response)
        elif "stop everything" in normalized or re.search(r"\bresume\b", normalized):
            self._audit(
                result="blocked",
                reason=f"Blocked kill-switch control attempt from source={message.source}.",
            )
        return KillSwitchDecision(False)

    @staticmethod
    def stop_response(active: tuple[str, ...]) -> str:
        stopped = ", ".join(active) if active else "no task or model call was running"
        return (
            f"Stopped: {stopped}. Nothing will restart until you say or type "
            "`resume`."
        )

    def _load_stopped(self) -> bool:
        if not self.state_path.exists():
            return False
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KillSwitchError(
                f"Could not read VISION kill-switch state: {self.state_path}"
            ) from exc
        if not isinstance(state, dict) or not isinstance(state.get("stopped"), bool):
            raise KillSwitchError(
                f"Invalid VISION kill-switch state: {self.state_path}"
            )
        return state["stopped"]

    def _save_stopped(self, stopped: bool) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.state_path.parent,
                prefix=".vision-kill-",
                suffix=".tmp",
                delete=False,
            ) as state_file:
                temporary_path = Path(state_file.name)
                json.dump({"stopped": stopped}, state_file)
                state_file.flush()
                os.fsync(state_file.fileno())
            os.replace(temporary_path, self.state_path)
        except OSError as exc:
            raise KillSwitchError(
                f"Could not persist VISION kill-switch state: {self.state_path}"
            ) from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _audit(self, *, result: str, reason: str) -> None:
        self.audit_fn(
            agent="vision",
            action="kill_switch",
            route="local",
            model="global-control",
            result=result,
            reason=reason,
        )


GLOBAL_KILL_SWITCH = KillSwitch()
