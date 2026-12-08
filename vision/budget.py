"""Audit-backed monthly provider spending guard."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from vision.audit import read_verified_events

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "limits.yaml"


class BudgetError(RuntimeError):
    """Raised when spend data cannot be safely evaluated."""


class BudgetExceededError(BudgetError):
    """Raised when a request reservation would exceed a provider cap."""


@dataclass(frozen=True)
class BudgetAllowance:
    provider: str
    spent_usd: Decimal
    reserved_usd: Decimal
    cap_usd: Decimal
    max_output_tokens: int
    max_input_tokens: int


@dataclass(frozen=True)
class AgentTaskAllowance:
    agent: str
    max_input_tokens: int
    max_time_seconds: float
    monthly_cost_cap_usd: Decimal
    spent_usd: Decimal


def estimate_tokens(text: str) -> int:
    """Estimate token use conservatively from UTF-8 bytes."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def estimate_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Estimate serialized chat input size, including message structure."""
    try:
        serialized = json.dumps(
            [dict(message) for message in messages],
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Model messages could not be serialized for size checking.") from exc
    return estimate_tokens(serialized)


class BudgetGuard:
    """Read the audit trail before allowing a provider request."""

    def __init__(
        self,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        *,
        model_config_path: Path | str = PROJECT_ROOT / "config.yaml",
    ) -> None:
        self.config_path = Path(config_path)
        self.model_config_path = Path(model_config_path)
        with self.config_path.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        if not isinstance(config, dict) or not isinstance(config.get("providers"), dict):
            raise BudgetError(f"Invalid budget configuration: {self.config_path}")
        self._config = config

        audit_path = config.get("audit_path")
        if not isinstance(audit_path, str) or not audit_path:
            raise BudgetError("Budget configuration must define audit_path.")
        self.audit_path = (self.config_path.parent / audit_path).resolve()
        self.providers: dict[str, dict[str, Any]] = config["providers"]
        self.route_providers = {
            route: provider
            for provider, settings in self.providers.items()
            for route in settings.get("routes", [])
        }

    def check(
        self,
        route: str,
        now: datetime | None = None,
        *,
        output_tokens: int | None = None,
    ) -> BudgetAllowance:
        provider = self.route_providers.get(route)
        if provider is None:
            raise BudgetError(f"No spending cap is configured for route {route!r}.")

        settings = self.providers[provider]
        free_routes = settings.get("free_routes", [])
        if not isinstance(free_routes, list) or any(
            not isinstance(free_route, str) for free_route in free_routes
        ):
            raise BudgetError(f"Invalid free route list for provider {provider!r}.")
        route_is_free = route in free_routes
        if route_is_free:
            try:
                with self.model_config_path.open(
                    "r", encoding="utf-8"
                ) as model_config_file:
                    model_config = yaml.safe_load(model_config_file)
            except (OSError, yaml.YAMLError) as exc:
                raise BudgetError(
                    f"Could not verify free route {route!r} against config.yaml."
                ) from exc
            model_list = (
                model_config.get("model_list")
                if isinstance(model_config, dict)
                else None
            )
            matching_models = []
            if isinstance(model_list, list):
                matching_models = [
                    entry["litellm_params"].get("model")
                    for entry in model_list
                    if isinstance(entry, dict)
                    and entry.get("model_name") == route
                    and isinstance(entry.get("litellm_params"), dict)
                ]
            if (
                len(matching_models) != 1
                or not isinstance(matching_models[0], str)
                or not matching_models[0].strip()
            ):
                raise BudgetError(
                    f"Could not find one configured model for free route {route!r} "
                    "in config.yaml."
                )
            configured_model = matching_models[0].casefold()
            if not (
                configured_model.startswith(("ollama/", "ollama_chat/"))
                or configured_model.endswith(":free")
            ):
                raise BudgetExceededError(
                    f"Free route {route!r} is configured with a non-free model in "
                    "config.yaml; use an Ollama model or a model ending in ':free', "
                    "or remove the route from free_routes."
                )
        try:
            cap = Decimal(str(settings["monthly_cap_usd"]))
            input_rate = Decimal(str(settings["input_cost_per_million_tokens_usd"]))
            output_rate = Decimal(str(settings["output_cost_per_million_tokens_usd"]))
            input_tokens = int(settings["max_input_tokens"])
            maximum_output_tokens = int(settings["max_output_tokens"])
            default_output_tokens = int(
                settings.get("default_output_tokens", maximum_output_tokens)
            )
        except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
            if provider != "ollama" and not route_is_free:
                raise BudgetExceededError(
                    f"Non-local route {route!r} needs a positive monthly cap and "
                    "positive input/output rates, or an explicit free-route entry."
                ) from exc
            raise BudgetError(f"Invalid budget settings for provider {provider!r}.") from exc

        requested_output_tokens = (
            default_output_tokens if output_tokens is None else output_tokens
        )
        if (
            isinstance(requested_output_tokens, bool)
            or not isinstance(requested_output_tokens, int)
            or requested_output_tokens < 0
            or requested_output_tokens > maximum_output_tokens
        ):
            raise BudgetError(
                f"Requested output token budget for {provider!r} must be between "
                f"0 and {maximum_output_tokens}."
            )
        if not all(value.is_finite() for value in (cap, input_rate, output_rate)):
            raise BudgetError(f"Budget settings for provider {provider!r} must be finite.")
        if (
            min(cap, input_rate, output_rate) < 0
            or min(input_tokens, maximum_output_tokens) < 0
        ):
            raise BudgetError(f"Budget settings for provider {provider!r} cannot be negative.")
        if provider != "ollama" and not route_is_free and min(
            cap,
            input_rate,
            output_rate,
        ) <= 0:
            raise BudgetExceededError(
                f"Non-local route {route!r} needs a positive monthly cap and "
                "positive input/output rates, or an explicit free-route entry."
            )
        if not 0 <= default_output_tokens <= maximum_output_tokens:
            raise BudgetError(
                f"Default output budget for provider {provider!r} exceeds its maximum."
            )

        reserve = (
            Decimal(input_tokens) * input_rate
            + Decimal(requested_output_tokens) * output_rate
        ) / Decimal(1_000_000)
        current_time = now or datetime.now(timezone.utc)
        spent = self._month_spend(provider, current_time)

        allowance = BudgetAllowance(
            provider=provider,
            spent_usd=spent,
            reserved_usd=reserve,
            cap_usd=cap,
            max_output_tokens=requested_output_tokens,
            max_input_tokens=input_tokens,
        )
        if spent + reserve > cap:
            raise BudgetExceededError(
                f"{provider} monthly cap would be exceeded: "
                f"${spent:.6f} spent + ${reserve:.6f} reserved "
                f"> ${cap:.2f} cap."
            )
        return allowance

    def check_agent(
        self,
        agent: str,
        input_tokens: int,
        *,
        estimated_time_seconds: float = 0.0,
        estimated_cost_usd: float = 0.0,
        now: datetime | None = None,
    ) -> AgentTaskAllowance:
        """Check per-agent input, duration, and monthly cost limits."""
        if not isinstance(agent, str) or not agent.strip():
            raise ValueError("agent must be a non-empty identifier.")
        agent_settings = self._config_agent_settings(agent)
        try:
            max_input_tokens = int(agent_settings["max_input_tokens"])
            max_time_seconds = float(agent_settings["max_time_seconds"])
            monthly_cap = Decimal(str(agent_settings["monthly_cost_cap_usd"]))
            estimated_cost = Decimal(str(estimated_cost_usd))
        except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
            raise BudgetError(f"Invalid task limits for agent {agent!r}.") from exc

        if (
            max_input_tokens < 1
            or not math.isfinite(max_time_seconds)
            or max_time_seconds <= 0
            or not monthly_cap.is_finite()
            or monthly_cap < 0
            or not estimated_cost.is_finite()
            or estimated_cost < 0
        ):
            raise BudgetError(f"Task limits for agent {agent!r} are invalid.")
        if input_tokens < 0:
            raise ValueError("Input token estimate cannot be negative.")
        if not math.isfinite(estimated_time_seconds) or estimated_time_seconds < 0:
            raise ValueError("Estimated task duration must be finite and non-negative.")
        if input_tokens > max_input_tokens:
            raise BudgetExceededError(
                f"{agent} task input is {input_tokens} tokens; "
                f"the per-agent cap is {max_input_tokens}."
            )
        if estimated_time_seconds > max_time_seconds:
            raise BudgetExceededError(
                f"{agent} task needs {estimated_time_seconds:.2f} seconds; "
                f"the per-agent cap is {max_time_seconds:.2f} seconds."
            )

        current_time = now or datetime.now(timezone.utc)
        spent = self._agent_month_spend(agent, current_time)
        if spent + estimated_cost > monthly_cap:
            raise BudgetExceededError(
                f"{agent} monthly cost cap would be exceeded: "
                f"${spent:.6f} spent + ${estimated_cost:.6f} reserved "
                f"> ${monthly_cap:.2f} cap."
            )
        return AgentTaskAllowance(
            agent=agent,
            max_input_tokens=max_input_tokens,
            max_time_seconds=max_time_seconds,
            monthly_cost_cap_usd=monthly_cap,
            spent_usd=spent,
        )

    def _config_agent_settings(self, agent: str) -> dict[str, Any]:
        agents = self._config.get("agents")
        if not isinstance(agents, dict):
            raise BudgetError("Budget configuration must define per-agent limits.")
        settings = agents.get(agent)
        if not isinstance(settings, dict):
            raise BudgetError(f"No task limits are configured for agent {agent!r}.")
        return settings

    def cost_for_tokens(self, route: str, tokens_in: int, tokens_out: int) -> float:
        """Calculate a conservative cost from the configured provider rates."""
        provider = self.route_providers.get(route)
        if provider is None:
            raise BudgetError(f"No spending cap is configured for route {route!r}.")
        settings = self.providers[provider]
        try:
            input_rate = Decimal(str(settings["input_cost_per_million_tokens_usd"]))
            output_rate = Decimal(str(settings["output_cost_per_million_tokens_usd"]))
        except (KeyError, TypeError, InvalidOperation) as exc:
            raise BudgetError(f"Invalid token rates for provider {provider!r}.") from exc
        if tokens_in < 0 or tokens_out < 0:
            raise ValueError("Token counts cannot be negative.")
        return float(
            (
                Decimal(tokens_in) * input_rate
                + Decimal(tokens_out) * output_rate
            )
            / Decimal(1_000_000)
        )

    def _month_spend(self, provider: str, now: datetime) -> Decimal:
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware.")

        month = now.astimezone(timezone.utc).strftime("%Y-%m")
        routes = set(self.providers[provider].get("routes", []))
        total = Decimal("0")
        events, verification = read_verified_events(self.audit_path)
        if not verification.valid:
            raise BudgetError(
                f"Audit log verification failed; budget check failed closed: "
                f"{verification.error}"
            )
        for line_number, event in enumerate(events, start=1):
            if event["route"] not in routes:
                continue
            try:
                event_time = datetime.fromisoformat(
                    event["time"].replace("Z", "+00:00")
                )
                cost = Decimal(str(event["cost"]))
            except (TypeError, ValueError, InvalidOperation) as exc:
                raise BudgetError(
                    f"Invalid audit spend data at record {line_number}; "
                    "spend check failed closed."
                ) from exc
            if cost < 0:
                raise BudgetError(
                    f"Negative audit cost at record {line_number}; "
                    "spend check failed closed."
                )
            if event_time.astimezone(timezone.utc).strftime("%Y-%m") == month:
                total += cost
        return total

    def _agent_month_spend(self, agent: str, now: datetime) -> Decimal:
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware.")
        month = now.astimezone(timezone.utc).strftime("%Y-%m")
        events, verification = read_verified_events(self.audit_path)
        if not verification.valid:
            raise BudgetError(
                f"Audit log verification failed; agent budget check failed closed: "
                f"{verification.error}"
            )
        total = Decimal("0")
        for line_number, event in enumerate(events, start=1):
            if event["agent"] != agent:
                continue
            try:
                event_time = datetime.fromisoformat(
                    event["time"].replace("Z", "+00:00")
                )
                cost = Decimal(str(event["cost"]))
            except (TypeError, ValueError, InvalidOperation) as exc:
                raise BudgetError(
                    f"Invalid audit spend data at record {line_number}; "
                    "agent cost check failed closed."
                ) from exc
            if not cost.is_finite() or cost < 0:
                raise BudgetError(
                    f"Invalid audit cost at record {line_number}; "
                    "agent cost check failed closed."
                )
            if event_time.astimezone(timezone.utc).strftime("%Y-%m") == month:
                total += cost
        return total
