"""Permission-tier lookup and interactive approval enforcement."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Literal

import yaml

from vision.audit import append_event
from vision.constants import AGENT_IDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "permissions.yaml"
PermissionTier = Literal["auto", "logged", "approval"]
APPROVAL_TIMEOUT_SECONDS = 30


class PermissionConfigurationError(RuntimeError):
    """Raised when permission settings are missing or invalid."""


def _configuration() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise PermissionConfigurationError("Permission configuration must be a mapping.")
    if set(config.get("tiers", [])) != {"auto", "logged", "approval"}:
        raise PermissionConfigurationError("Permission tiers must be auto, logged, approval.")
    if config.get("default_tier") != "approval":
        raise PermissionConfigurationError("Unknown actions must default to approval.")
    agents = config.get("agents")
    if not isinstance(agents, dict) or set(agents) != AGENT_IDS:
        raise PermissionConfigurationError("Permission maps must cover all configured agents.")
    return config


def permission_tier(agent: str, tool: str) -> PermissionTier:
    """Return a configured tier; unlisted tools and agents require approval."""
    if not isinstance(agent, str) or not agent.strip():
        raise ValueError("agent must be a non-empty identifier.")
    if not isinstance(tool, str) or not tool.strip():
        raise ValueError("tool must be a non-empty identifier.")
    config = _configuration()
    tier = config["agents"].get(agent, {}).get(tool, config["default_tier"])
    if tier not in {"auto", "logged", "approval"}:
        raise PermissionConfigurationError(
            f"Invalid permission tier configured for {agent!r}/{tool!r}."
        )
    return tier


def _read_windows_approval(prompt: str) -> str:
    import msvcrt

    print(prompt, end="", flush=True)
    deadline = time.monotonic() + APPROVAL_TIMEOUT_SECONDS
    response: list[str] = []
    while time.monotonic() < deadline:
        if not msvcrt.kbhit():
            time.sleep(0.05)
            continue
        character = msvcrt.getwch()
        if character in {"\r", "\n"}:
            print()
            return "".join(response)
        if character in {"\x00", "\xe0"}:
            msvcrt.getwch()
        elif character == "\x03":
            raise KeyboardInterrupt
        elif character == "\b":
            if response:
                response.pop()
                print("\b \b", end="", flush=True)
        elif character.isprintable():
            response.append(character)
            print(character, end="", flush=True)
    print()
    raise TimeoutError("Approval prompt timed out.")


def _read_approval(prompt: str) -> str:
    if os.name == "nt" and sys.stdin.isatty():
        return _read_windows_approval(prompt)
    return input(prompt)


def check_permission(agent: str, tool: str) -> bool:
    """Authorize a configured action and audit the tier and resulting decision."""
    tier = permission_tier(agent, tool)
    allowed = tier != "approval"
    reason = f"Tool {tool!r} uses tier {tier!r}."
    if tier == "approval":
        denial_reason = "User denied."
        try:
            response = _read_approval(f"Allow {agent} to run {tool}? [y/N]: ")
        except EOFError:
            response = ""
            denial_reason = "No interactive approval was available."
        except TimeoutError:
            response = ""
            denial_reason = "Approval prompt timed out."
        allowed = response.strip().casefold() in {"y", "yes"}
        reason += " User approved." if allowed else f" {denial_reason}"

    append_event(
        agent=agent,
        action="permission_check",
        route="local",
        model="permissions",
        result="success" if allowed else "blocked",
        reason=reason,
    )
    return allowed
