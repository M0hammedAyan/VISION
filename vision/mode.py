"""Persisted, source-gated operating modes for the VISION agent."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from vision.audit import append_event
from vision.messages import IncomingMessage, is_user_source

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE_PATH = PROJECT_ROOT / "data" / "vision_session.json"
Mode = Literal["AUTO", "CLOUD", "PRIVATE"]
UNRECOGNIZED_MODE_MESSAGE = (
    "I didn't recognise that as a mode command. "
    "Say: go private, use cloud, or auto mode."
)
MODE_PHRASES: dict[str, Mode] = {
    "auto mode": "AUTO",
    "go auto": "AUTO",
    "switch to auto": "AUTO",
    "switch to auto mode": "AUTO",
    "use auto": "AUTO",
    "use cloud": "CLOUD",
    "cloud mode": "CLOUD",
    "go cloud": "CLOUD",
    "switch to cloud": "CLOUD",
    "switch to cloud model": "CLOUD",
    "switch to cloud mode": "CLOUD",
    "go private": "PRIVATE",
    "private mode": "PRIVATE",
    "use private": "PRIVATE",
    "switch to private": "PRIVATE",
    "switch to private mode": "PRIVATE",
    "go local": "PRIVATE",
    "local mode": "PRIVATE",
    "use local": "PRIVATE",
    "switch to local": "PRIVATE",
    "switch to local model": "PRIVATE",
    "switch to local mode": "PRIVATE",
}
MODE_ACTION_PATTERN = re.compile(r"\b(?:switch|change|use|go)\b", re.IGNORECASE)
MODE_TARGET_PATTERN = re.compile(
    r"\b(?:mode|cloud|private|local|auto)\b",
    re.IGNORECASE,
)
DIRECT_AGENT_IDS = frozenset({"jarvis", "friday", "edith", "dume", "u", "ultron"})
DIRECT_ADDRESS_PATTERN = re.compile(
    r"(?i)^(?:"
    r"ask\s+(?P<ask_agent>jarvis|friday|edith|dume|dum-e|ultron|u)"
    r"\s+to\s+(?P<ask_instruction>\S.*)"
    r"|hey\s+(?P<hey_agent>jarvis|friday|edith|dume|dum-e|ultron|u)"
    r"\s+(?P<hey_instruction>\S.*)"
    r"|(?P<plain_agent>jarvis|friday|edith|dume|dum-e|ultron|u)"
    r"(?P<plain_separator>\s*[,:\-]\s*|\s+)"
    r"(?P<plain_instruction>\S.*))$",
    re.DOTALL,
)


class ModeStateError(RuntimeError):
    """Raised when persisted mode state cannot be safely read or written."""


class ModeTaskUnsupported(RuntimeError):
    """Raised when a task has no implementation for the active privacy mode."""


@dataclass(frozen=True)
class ModeDecision:
    handled: bool
    response: str | None = None


def _normalize_phrase(content: str) -> str:
    phrase = content.casefold().strip()
    phrase = re.sub(r"^vision[\s,:-]+", "", phrase)
    return re.sub(r"[.!?]+$", "", phrase).strip()


def parse_direct_address(content: str) -> tuple[str, str] | None:
    """Parse explicit agent addressing while keeping bare U unambiguous."""
    match = DIRECT_ADDRESS_PATTERN.fullmatch(content.strip())
    if match is None:
        return None
    for prefix in ("ask", "hey"):
        agent_id = match.group(f"{prefix}_agent")
        instruction = match.group(f"{prefix}_instruction")
        if agent_id is not None and instruction is not None:
            return agent_id.casefold().replace("dum-e", "dume"), instruction.strip()

    agent_id = match.group("plain_agent")
    separator = match.group("plain_separator")
    instruction = match.group("plain_instruction")
    if agent_id is None or separator is None or instruction is None:
        return None
    if agent_id.casefold() == "u" and separator.strip() not in {",", ":", "-"}:
        return None
    return agent_id.casefold().replace("dum-e", "dume"), instruction.strip()


class ModeController:
    """Control mode changes only from user voice or text messages."""

    def __init__(self, state_path: Path | str = DEFAULT_STATE_PATH) -> None:
        self.state_path = Path(state_path)
        self.mode, self.reply_target = self._load_state()

    def _load_state(self) -> tuple[Mode, str]:
        if not self.state_path.exists():
            return "AUTO", "vision"
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModeStateError(f"Could not read VISION session state: {self.state_path}") from exc
        if not isinstance(state, dict) or state.get("mode") not in {"AUTO", "CLOUD", "PRIVATE"}:
            raise ModeStateError(f"Invalid VISION mode state: {self.state_path}")
        reply_target = state.get("reply_target", "vision")
        if reply_target != "vision" and reply_target not in DIRECT_AGENT_IDS:
            raise ModeStateError(f"Invalid VISION reply target: {self.state_path}")
        return state["mode"], reply_target

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"mode": self.mode, "reply_target": self.reply_target},
            ensure_ascii=False,
        )
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.state_path.parent,
                prefix=".vision-session-",
                suffix=".tmp",
                delete=False,
            ) as state_file:
                temporary_path = Path(state_file.name)
                state_file.write(payload)
                state_file.flush()
                os.fsync(state_file.fileno())
            os.replace(temporary_path, self.state_path)
        except OSError as exc:
            raise ModeStateError(f"Could not save VISION session state: {self.state_path}") from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _requested_mode(content: str) -> Mode | None:
        normalized = _normalize_phrase(content)
        for phrase, mode in MODE_PHRASES.items():
            if normalized == phrase:
                return mode
        return None

    @staticmethod
    def _looks_like_unrecognized_mode_intent(content: str) -> bool:
        normalized = _normalize_phrase(content)
        return bool(
            MODE_ACTION_PATTERN.search(normalized)
            and MODE_TARGET_PATTERN.search(normalized)
        )

    @staticmethod
    def _contains_control_attempt(content: str) -> bool:
        normalized = _normalize_phrase(content)
        return (
            any(phrase in normalized for phrase in MODE_PHRASES)
            or "respond to vision" in normalized
            or parse_direct_address(content) is not None
        )

    def set_reply_target(self, target: str, source: str) -> None:
        if target != "vision" and target not in DIRECT_AGENT_IDS:
            raise ValueError(f"Unknown reply target: {target!r}.")
        if not is_user_source(source):
            append_event(
                agent="vision",
                action="control_attempt",
                route="local",
                model="reply-router",
                result="blocked",
                reason=f"Blocked reply-target change from source={source}.",
            )
            return
        previous = self.reply_target
        self.reply_target = target
        if previous != target:
            self._save_state()
        append_event(
            agent="vision",
            action="reply_target_change",
            route="local",
            model="reply-router",
            result="success",
            reason=f"User changed reply target from {previous} to {target}.",
        )

    def handle_message(self, message: IncomingMessage) -> ModeDecision:
        requested = self._requested_mode(message.content)
        if is_user_source(message.source):
            if _normalize_phrase(message.content) == "respond to vision":
                self.set_reply_target("vision", message.source)
                return ModeDecision(True, "Responding to VISION.")
            if requested is None:
                if self._looks_like_unrecognized_mode_intent(message.content):
                    append_event(
                        agent="vision",
                        action="mode_command_unrecognized",
                        route="local",
                        model="mode-controller",
                        result="blocked",
                        reason="User mode intent did not match a supported command.",
                    )
                    return ModeDecision(True, UNRECOGNIZED_MODE_MESSAGE)
                return ModeDecision(False)
            previous = self.mode
            self.mode = requested
            if self.mode != previous:
                self._save_state()
            append_event(
                agent="vision",
                action="mode_change",
                route="local",
                model="mode-controller",
                result="success",
                reason=f"User changed mode from {previous} to {self.mode}.",
            )
            return ModeDecision(True, f"Mode set to {self.mode}.")

        if self._contains_control_attempt(message.content):
            append_event(
                agent="vision",
                action="control_attempt",
                route="local",
                model="mode-controller",
                result="blocked",
                reason=f"Blocked mode-control attempt from source={message.source}.",
            )
        return ModeDecision(False)

    def require_task_support(self, task_kind: str) -> None:
        if self.mode != "PRIVATE":
            return
        task = task_kind.casefold()
        if task == "video":
            reason = (
                "PRIVATE mode cannot run video tasks because no local video "
                "processing route is configured."
            )
        elif task in {"briefing", "web", "web_search"}:
            reason = (
                "PRIVATE mode cannot run web briefings because fetching news "
                "requires an external search service."
            )
        else:
            return
        append_event(
            agent="vision",
            action="task_blocked",
            route="local",
            model="mode-controller",
            result="blocked",
            reason=f"task={task}; {reason}",
        )
        raise ModeTaskUnsupported(reason)
