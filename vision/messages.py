"""Source-tagged messages used at VISION's trust boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MessageSource = Literal["user_voice", "user_text", "agent", "external"]
USER_SOURCES = frozenset({"user_voice", "user_text"})
MESSAGE_SOURCES = USER_SOURCES | {"agent", "external"}


@dataclass(frozen=True)
class IncomingMessage:
    content: str
    source: MessageSource

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or self.source not in MESSAGE_SOURCES:
            raise ValueError(f"Unknown message source: {self.source!r}.")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("Message content cannot be empty.")


def is_user_source(source: str) -> bool:
    """Return whether a source is allowed to issue user control commands."""
    return source in USER_SOURCES
