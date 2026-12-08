"""Client for the local LiteLLM Proxy."""

from __future__ import annotations

import os
import math
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import yaml

from vision.audit import append_event
from vision.budget import (
    BudgetError,
    BudgetExceededError,
    BudgetGuard,
    estimate_messages_tokens,
)
from vision.permissions import check_permission
from vision.runtime import LOCAL_INFERENCE_LOCK
from vision.secrets import SecretStoreError, get_secret

GATEWAY_URL = "http://127.0.0.1:4000/v1/chat/completions"
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
_MODEL_CALL_LOCK = threading.Lock()


class GatewayError(RuntimeError):
    """Raised when a configured gateway call cannot be completed."""


@lru_cache(maxsize=1)
def _configured_models() -> dict[str, str]:
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    models = {
        model["model_name"]: model["litellm_params"]["model"]
        for model in config.get("model_list", [])
        if isinstance(model, dict)
        and isinstance(model.get("model_name"), str)
        and isinstance(model.get("litellm_params"), dict)
        and isinstance(model["litellm_params"].get("model"), str)
    }
    if not models:
        raise GatewayError(f"No model routes are configured in {CONFIG_PATH}.")
    return models


def _usage_count(usage: Mapping[str, Any], primary: str, alternate: str) -> int:
    if primary not in usage and alternate not in usage:
        raise GatewayError(f"LiteLLM response did not contain {primary}.")
    value = usage.get(primary, usage.get(alternate, 0))
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise GatewayError(f"LiteLLM returned an invalid {primary} token count.")
    return value


def _append_model_event(
    *,
    agent: str,
    route: str,
    model: str,
    result: str,
    reason: str,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost: float = 0.0,
) -> None:
    append_event(
        agent=agent,
        action="llm_completion",
        route=route,
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost=cost,
        result=result,
        reason=reason,
    )


def call_model(
    route: str,
    messages: Sequence[Mapping[str, Any]],
    agent: str,
) -> dict[str, Any]:
    """Send an OpenAI-compatible chat request through the local proxy.

    LiteLLM Proxy handles provider failures and applies configured fallbacks.
    """
    models = _configured_models()
    if route not in models:
        raise ValueError(f"Unknown model route {route!r}.")
    if not agent.strip():
        raise ValueError("agent must be a non-empty identifier.")
    if not check_permission(agent, "llm_completion"):
        _append_model_event(
            agent=agent,
            route=route,
            model=models[route],
            result="blocked",
            reason="LLM request permission was denied.",
        )
        raise GatewayError("Permission was denied for the LLM request.")

    with _MODEL_CALL_LOCK, LOCAL_INFERENCE_LOCK:
        return _call_model_locked(route, messages, agent, models[route])


def _call_model_locked(
    route: str,
    messages: Sequence[Mapping[str, Any]],
    agent: str,
    model: str,
) -> dict[str, Any]:
    budget = BudgetGuard()
    try:
        allowance = budget.check(route)
    except BudgetExceededError as exc:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="blocked",
            reason=str(exc),
        )
        raise

    estimated_input_tokens = 0
    try:
        estimated_input_tokens = estimate_messages_tokens(messages)
        if estimated_input_tokens > allowance.max_input_tokens:
            raise BudgetExceededError(
                f"Model input is {estimated_input_tokens} tokens; "
                f"the route cap is {allowance.max_input_tokens}."
            )
        estimated_cost = budget.cost_for_tokens(
            route,
            estimated_input_tokens,
            allowance.max_output_tokens,
        )
        agent_allowance = budget.check_agent(
            agent,
            estimated_input_tokens,
            estimated_cost_usd=estimated_cost,
        )
    except (BudgetError, ValueError) as exc:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="blocked",
            reason=f"Model input or per-agent cap blocked the request ({type(exc).__name__}).",
            tokens_in=estimated_input_tokens,
        )
        raise

    try:
        gateway_key = os.environ.get("LITELLM_MASTER_KEY") or get_secret(
            "LITELLM_MASTER_KEY"
        )
    except SecretStoreError as exc:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason="Gateway credential lookup failed.",
        )
        raise GatewayError("Could not load LITELLM_MASTER_KEY from Credential Manager.") from exc
    if not gateway_key:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason="Gateway credential is not configured.",
        )
        raise GatewayError("LITELLM_MASTER_KEY is not available in Credential Manager.")

    try:
        response = httpx.post(
            GATEWAY_URL,
            headers={"Authorization": f"Bearer {gateway_key}"},
            json={
                "model": route,
                "messages": [dict(message) for message in messages],
                "metadata": {"agent": agent},
                "max_tokens": allowance.max_output_tokens,
            },
            timeout=agent_allowance.max_time_seconds,
        )
    except httpx.RequestError as exc:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason="Gateway network request failed.",
        )
        raise GatewayError(f"Could not reach the LiteLLM gateway at {GATEWAY_URL}.") from exc

    if response.is_error:
        reason = f"LiteLLM returned HTTP {response.status_code}."
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason=reason,
        )
        raise GatewayError(reason)

    try:
        result = response.json()
    except ValueError as exc:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason="LiteLLM returned invalid JSON.",
        )
        raise GatewayError("LiteLLM returned invalid JSON.") from exc
    if not isinstance(result, dict):
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason="LiteLLM returned an unexpected response shape.",
        )
        raise GatewayError("LiteLLM returned an unexpected response shape.")

    tokens_in = 0
    tokens_out = 0
    cost = 0.0
    try:
        usage = result.get("usage")
        if not isinstance(usage, dict):
            raise GatewayError("LiteLLM response did not contain usage metadata.")
        tokens_in = _usage_count(usage, "prompt_tokens", "input_tokens")
        tokens_out = _usage_count(usage, "completion_tokens", "output_tokens")
        if allowance.provider != "ollama":
            response_cost = response.headers.get("x-litellm-response-cost")
            if response_cost is not None:
                cost = float(response_cost)
            else:
                cost = budget.cost_for_tokens(route, tokens_in, tokens_out)
        if cost < 0 or not math.isfinite(cost):
            raise GatewayError("LiteLLM returned an invalid response cost.")
    except (GatewayError, BudgetError, ValueError) as exc:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason="LiteLLM response usage or cost metadata was invalid.",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
        if isinstance(exc, GatewayError):
            raise
        raise GatewayError("LiteLLM returned invalid usage or cost metadata.") from exc
    actual_model = result.get("model")
    if not isinstance(actual_model, str) or not actual_model:
        actual_model = model
    _append_model_event(
        agent=agent,
        route=route,
        model=actual_model,
        result="success",
        reason="Model request completed.",
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost=cost,
    )
    return result
