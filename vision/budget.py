"""Audit-backed monthly provider spending guard."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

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


class BudgetGuard:
    """Read the audit trail before allowing a provider request."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)
        with self.config_path.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        if not isinstance(config, dict) or not isinstance(config.get("providers"), dict):
            raise BudgetError(f"Invalid budget configuration: {self.config_path}")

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
    ) -> BudgetAllowance:
        provider = self.route_providers.get(route)
        if provider is None:
            raise BudgetError(f"No spending cap is configured for route {route!r}.")

        settings = self.providers[provider]
        try:
            cap = Decimal(str(settings["monthly_cap_usd"]))
            input_rate = Decimal(str(settings["input_cost_per_million_tokens_usd"]))
            output_rate = Decimal(str(settings["output_cost_per_million_tokens_usd"]))
            input_tokens = int(settings["max_input_tokens"])
            output_tokens = int(settings["max_output_tokens"])
        except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
            raise BudgetError(f"Invalid budget settings for provider {provider!r}.") from exc

        if min(cap, input_rate, output_rate) < 0 or min(input_tokens, output_tokens) < 0:
            raise BudgetError(f"Budget settings for provider {provider!r} cannot be negative.")

        reserve = (
            Decimal(input_tokens) * input_rate
            + Decimal(output_tokens) * output_rate
        ) / Decimal(1_000_000)
        current_time = now or datetime.now(timezone.utc)
        spent = self._month_spend(provider, current_time)

        allowance = BudgetAllowance(
            provider=provider,
            spent_usd=spent,
            reserved_usd=reserve,
            cap_usd=cap,
            max_output_tokens=output_tokens,
        )
        if spent + reserve > cap:
            raise BudgetExceededError(
                f"{provider} monthly cap would be exceeded: "
                f"${spent:.6f} spent + ${reserve:.6f} reserved "
                f"> ${cap:.2f} cap."
            )
        return allowance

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
