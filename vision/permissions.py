"""Permission-tier lookup and interactive approval enforcement."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml

from vision.audit import append_event
from vision.constants import AGENT_IDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "permissions.yaml"
PermissionTier = Literal["auto", "logged", "approval"]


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


def check_permission(agent: str, tool: str) -> bool:
    """Authorize a configured action and audit the tier and resulting decision."""
    tier = permission_tier(agent, tool)
    allowed = tier != "approval"
    reason = f"Tool {tool!r} uses tier {tier!r}."
    if tier == "approval":
        try:
            response = input(f"Allow {agent} to run {tool}? [y/N]: ")
        except EOFError:
            response = ""
            reason += " No interactive approval was available."
        allowed = response.strip().casefold() in {"y", "yes"}
        reason += " User approved." if allowed else " User denied."

    append_event(
        agent=agent,
        action="permission_check",
        route="local",
        model="permissions",
        result="success" if allowed else "blocked",
        reason=reason,
    )
    return allowed
