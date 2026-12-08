"""Local rule-based detection of personal and sensitive text entities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTACTS_PATH = PROJECT_ROOT / "config" / "contacts.yaml"
SensitivityLabel = Literal["public", "personal", "sensitive"]

_PATTERNS = (
    (
        "secret",
        re.compile(
            r"(?i)\b(?:password|passwd|passcode|pwd|secret|api[\s_-]?key|"
            r"access[\s_-]?token)\b\s*[:=]\s*"
            r"(?P<value>(?:\"[^\"]{4,}\"|'[^']{4,}'|[^\s,;]{4,}))"
        ),
        "sensitive",
        100,
    ),
    (
        "api_key",
        re.compile(r"\b(?P<value>sk-[A-Za-z0-9_-]{16,})\b"),
        "sensitive",
        99,
    ),
    (
        "aadhaar",
        re.compile(r"(?<!\d)(?P<value>[2-9]\d{3}[ -]?\d{4}[ -]?\d{4})(?!\d)"),
        "sensitive",
        98,
    ),
    (
        "pan",
        re.compile(r"(?i)\b(?P<value>[A-Z]{5}\d{4}[A-Z])\b"),
        "sensitive",
        97,
    ),
    (
        "upi_id",
        re.compile(
            r"(?i)\b(?P<value>[A-Z0-9][A-Z0-9._-]{1,63}@"
            r"(?:okaxis|okhdfcbank|okicici|oksbi|ybl|ibl|axl|apl|paytm|upi|"
            r"phonepe|freecharge))\b"
        ),
        "sensitive",
        96,
    ),
    (
        "email",
        re.compile(
            r"(?i)\b(?P<value>[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
            r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
            r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+)\b"
        ),
        "personal",
        80,
    ),
    (
        "phone",
        re.compile(
            r"(?<!\d)(?P<value>(?:\+?91[\s.-]?)?[6-9]\d{9})(?!\d)"
            r"|(?<!\w)(?P<international>\+?\d{1,3}[\s().-]\d{2,4}"
            r"[\s().-]\d{3,4}(?:[\s.-]\d{3,4})?)(?!\w)"
        ),
        "personal",
        75,
    ),
    (
        "file_path",
        re.compile(
            r"(?i)(?P<value>(?<![\w])[A-Z]:\\"
            r"(?:[^\\/:*?\"<>|\r\n]+\\)*[^\\/:*?\"<>|\r\n]+|"
            r"(?<![\w])/(?:Users|home|tmp|var|etc|mnt)/[^\s\"'<>]+)"
        ),
        "personal",
        70,
    ),
)


@dataclass(frozen=True)
class MatchedEntity:
    kind: str
    value: str
    start: int
    end: int
    label: SensitivityLabel


@dataclass(frozen=True)
class SensitivityResult:
    label: SensitivityLabel
    matched_entities: tuple[MatchedEntity, ...]


def _contact_names(path: Path) -> tuple[str, ...]:
    with path.open("r", encoding="utf-8") as contacts_file:
        config = yaml.safe_load(contacts_file)
    if not isinstance(config, dict):
        raise ValueError(f"Contacts configuration must be a mapping: {path}")
    names = config.get("names", [])
    if not isinstance(names, list) or any(
        not isinstance(name, str) or not name.strip() for name in names
    ):
        raise ValueError("config/contacts.yaml names must be a list of non-empty strings.")
    return tuple(name.strip() for name in names)


def _candidates(text: str, contacts_path: Path) -> list[tuple[int, int, MatchedEntity]]:
    candidates: list[tuple[int, int, MatchedEntity]] = []
    for kind, pattern, label, priority in _PATTERNS:
        for match in pattern.finditer(text):
            group = "value" if "value" in match.groupdict() else "international"
            if group not in match.groupdict() or match.group(group) is None:
                group = "international"
            start, end = match.span(group)
            candidates.append(
                (
                    priority,
                    start,
                    MatchedEntity(kind, match.group(group), start, end, label),
                )
            )

    for name in _contact_names(contacts_path):
        pattern = re.compile(
            rf"(?<!\w){re.escape(name)}(?!\w)",
            re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            candidates.append(
                (
                    65,
                    match.start(),
                    MatchedEntity(
                        "contact_name",
                        match.group(),
                        match.start(),
                        match.end(),
                        "personal",
                    ),
                )
            )
    return candidates


def detect_sensitive_entities(
    text: str,
    contacts_path: Path | str = CONTACTS_PATH,
) -> SensitivityResult:
    """Classify text locally and return non-overlapping entity spans."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    if not text:
        return SensitivityResult("public", ())

    contacts_file = Path(contacts_path)
    candidates = _candidates(text, contacts_file)
    selected: list[tuple[int, int, MatchedEntity]] = []
    occupied: list[tuple[int, int]] = []
    for candidate in sorted(candidates, key=lambda item: (-item[0], item[1])):
        entity = candidate[2]
        if any(entity.start < end and start < entity.end for start, end in occupied):
            continue
        selected.append(candidate)
        occupied.append((entity.start, entity.end))

    entities = tuple(
        item[2] for item in sorted(selected, key=lambda item: item[2].start)
    )
    if any(entity.label == "sensitive" for entity in entities):
        label: SensitivityLabel = "sensitive"
    elif entities:
        label = "personal"
    else:
        label = "public"
    return SensitivityResult(label, entities)
