"""Append-only, hash-chained JSONL audit log for VISION."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import msvcrt
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_PATH = PROJECT_ROOT / "data" / "audit.jsonl"
GENESIS_HASH = "0" * 64
RECORD_FIELDS = {
    "time",
    "agent",
    "action",
    "route",
    "model",
    "tokens_in",
    "tokens_out",
    "cost",
    "result",
    "reason",
    "previous_hash",
    "hash",
}
MODEL_CALL_FIELDS = {
    "requested_route",
    "served_model",
    "fallback_used",
}
_SECRET_PATTERNS = (
    re.compile(r"(?i)\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"(?i)\b(?:OPENROUTER_API_KEY|LITELLM_MASTER_KEY)\s*[:=]\s*\S+"),
)


class AuditError(RuntimeError):
    """Raised when an audit record cannot be safely written."""


@dataclass(frozen=True)
class AuditVerification:
    valid: bool
    records: int
    error: str | None = None


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        lock_file.seek(0, os.SEEK_END)
        if lock_file.tell() == 0:
            lock_file.write(b"\0")
            lock_file.flush()
        while True:
            lock_file.seek(0)
            try:
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.05)
        try:
            yield
        finally:
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)


def _canonical_json(record: dict[str, Any]) -> bytes:
    return json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _record_hash(record: dict[str, Any]) -> str:
    payload = {key: value for key, value in record.items() if key != "hash"}
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _safe_reason(reason: str) -> str:
    result = " ".join(reason.split())[:500]
    for pattern in _SECRET_PATTERNS:
        result = pattern.sub("[REDACTED]", result)
    return result


def _validate_event(event: dict[str, Any]) -> None:
    event_fields = set(event)
    if event_fields not in (RECORD_FIELDS, RECORD_FIELDS | MODEL_CALL_FIELDS):
        raise ValueError("Audit record fields do not match the required schema.")
    for field in ("time", "agent", "action", "route", "model", "reason",
                  "previous_hash", "hash"):
        if not isinstance(event[field], str):
            raise ValueError(f"Audit field {field!r} must be a string.")
    if MODEL_CALL_FIELDS <= event_fields:
        for field in ("requested_route", "served_model"):
            if not isinstance(event[field], str) or not event[field].strip():
                raise ValueError(f"Audit field {field!r} must be a non-empty string.")
        if type(event["fallback_used"]) is not bool:
            raise ValueError("Audit field 'fallback_used' must be a boolean.")
    timestamp = datetime.fromisoformat(event["time"].replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("Audit timestamps must include a timezone.")
    for field in ("tokens_in", "tokens_out"):
        value = event[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Audit field {field!r} must be a non-negative integer.")
    cost = event["cost"]
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        raise ValueError("Audit cost must be numeric.")
    if not math.isfinite(float(cost)) or cost < 0:
        raise ValueError("Audit cost must be finite and non-negative.")
    if event["result"] not in {"success", "blocked", "error"}:
        raise ValueError("Audit result must be success, blocked, or error.")


def _read_verified_unlocked(path: Path) -> tuple[list[dict[str, Any]], AuditVerification]:
    if not path.exists():
        return [], AuditVerification(valid=True, records=0)

    events: list[dict[str, Any]] = []
    previous_hash = GENESIS_HASH
    try:
        with path.open("r", encoding="utf-8") as audit_file:
            for line_number, line in enumerate(audit_file, start=1):
                if not line.strip():
                    return events, AuditVerification(
                        valid=False,
                        records=len(events),
                        error=f"Blank line at line {line_number}.",
                    )
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError("JSON value must be an object.")
                    _validate_event(event)
                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    return events, AuditVerification(
                        valid=False,
                        records=len(events),
                        error=f"Invalid record at line {line_number}: {exc}",
                    )
                if event["previous_hash"] != previous_hash:
                    return events, AuditVerification(
                        valid=False,
                        records=len(events),
                        error=f"Previous hash mismatch at line {line_number}.",
                    )
                expected_hash = _record_hash(event)
                if not hmac.compare_digest(event["hash"], expected_hash):
                    return events, AuditVerification(
                        valid=False,
                        records=len(events),
                        error=f"Hash mismatch at line {line_number}.",
                    )
                events.append(event)
                previous_hash = event["hash"]
    except OSError as exc:
        return events, AuditVerification(
            valid=False,
            records=len(events),
            error=f"Could not read the audit log: {exc}",
        )
    return events, AuditVerification(valid=True, records=len(events))


def read_verified_events(
    path: Path | str = DEFAULT_AUDIT_PATH,
) -> tuple[list[dict[str, Any]], AuditVerification]:
    """Read events only after validating their complete hash chain."""
    audit_path = Path(path)
    with _file_lock(audit_path):
        return _read_verified_unlocked(audit_path)


def append_event(
    *,
    agent: str,
    action: str,
    route: str,
    model: str,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost: float = 0.0,
    result: str,
    reason: str = "",
    requested_route: str | None = None,
    served_model: str | None = None,
    fallback_used: bool | None = None,
    path: Path | str = DEFAULT_AUDIT_PATH,
) -> dict[str, Any]:
    """Append one validated event and return the exact record written."""
    model_call_fields = (requested_route, served_model, fallback_used)
    if action == "llm_completion" and any(value is None for value in model_call_fields):
        raise AuditError("Model-call audit records require route metadata.")
    if any(value is not None for value in model_call_fields) and any(
        value is None for value in model_call_fields
    ):
        raise AuditError("Model-call route metadata must be provided together.")

    audit_path = Path(path)
    with _file_lock(audit_path):
        events, verification = _read_verified_unlocked(audit_path)
        if not verification.valid:
            raise AuditError(
                f"Refusing to append to an invalid audit log: {verification.error}"
            )
        previous_hash = events[-1]["hash"] if events else GENESIS_HASH
        record: dict[str, Any] = {
            "time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "agent": agent,
            "action": action,
            "route": route,
            "model": model,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost": float(cost),
            "result": result,
            "reason": _safe_reason(reason),
            "previous_hash": previous_hash,
        }
        if all(value is not None for value in model_call_fields):
            record.update(
                requested_route=requested_route,
                served_model=served_model,
                fallback_used=fallback_used,
            )
        record["hash"] = _record_hash(record)
        try:
            _validate_event(record)
        except (ValueError, TypeError) as exc:
            raise AuditError(f"Invalid audit event: {exc}") from exc

        audit_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with audit_path.open("a", encoding="utf-8", newline="\n") as audit_file:
                audit_file.write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                )
                audit_file.flush()
                os.fsync(audit_file.fileno())
        except OSError as exc:
            raise AuditError(f"Could not append to {audit_path}.") from exc
        return record


def verify_audit(path: Path | str = DEFAULT_AUDIT_PATH) -> AuditVerification:
    """Verify all JSONL records and their previous-record hash links."""
    _, verification = read_verified_events(path)
    return verification


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("--path", type=Path, default=DEFAULT_AUDIT_PATH)
    args = parser.parse_args(argv)
    verification = verify_audit(args.path)
    if verification.valid:
        print(f"Audit log valid: {verification.records} record(s).")
        return 0
    print(
        f"Audit log invalid after {verification.records} valid record(s): "
        f"{verification.error}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
