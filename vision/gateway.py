"""Client for the local LiteLLM Proxy."""

from __future__ import annotations

import asyncio
import os
import math
import threading
import uuid
from concurrent.futures import Future
from functools import lru_cache
from pathlib import Path
from threading import Event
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
from vision.control import GLOBAL_KILL_SWITCH, KillSwitch
from vision.constants import GATEWAY_HOST, GATEWAY_PORT
from vision.permissions import check_permission
from vision.runtime import LOCAL_INFERENCE_LOCK
from vision.secrets import SecretStoreError, get_secret

GATEWAY_BASE_URL = f"http://{GATEWAY_HOST}:{GATEWAY_PORT}"
GATEWAY_URL = f"{GATEWAY_BASE_URL}/v1/chat/completions"
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
_MODEL_CALL_LOCK = threading.Lock()


class GatewayError(RuntimeError):
    """Raised when a configured gateway call cannot be completed."""


class GatewayCancelledError(GatewayError):
    """Raised when the global kill switch cancels a model request."""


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


def configured_model_name(route: str) -> str:
    """Return the configured provider model behind a public route name."""
    models = _configured_models()
    try:
        return models[route]
    except KeyError as exc:
        raise ValueError(f"Unknown model route {route!r}.") from exc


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
    requested_route: str | None = None,
    served_model: str | None = None,
    fallback_used: bool = False,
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
        requested_route=requested_route if requested_route is not None else route,
        served_model=served_model if served_model is not None else model,
        fallback_used=fallback_used,
    )


def call_model(
    route: str,
    messages: Sequence[Mapping[str, Any]],
    agent: str,
    *,
    kill_switch: KillSwitch | None = None,
    max_output_tokens: int | None = None,
    requested_route: str | None = None,
) -> dict[str, Any]:
    """Send an OpenAI-compatible chat request through the local proxy.

    LiteLLM Proxy handles provider failures and applies configured fallbacks.
    """
    models = _configured_models()
    if route not in models:
        raise ValueError(f"Unknown model route {route!r}.")
    if requested_route is None:
        requested_route = route
    elif not isinstance(requested_route, str) or not requested_route.strip():
        raise ValueError("requested_route must be a non-empty route name.")
    if requested_route not in models:
        raise ValueError(f"Unknown requested model route {requested_route!r}.")
    fallback_used = requested_route != route
    if not agent.strip():
        raise ValueError("agent must be a non-empty identifier.")
    controller = kill_switch or GLOBAL_KILL_SWITCH
    if controller.is_stopped:
        _append_model_event(
            agent=agent,
            route=route,
            model=models[route],
            result="cancelled",
            reason="Model request blocked because VISION is stopped.",
            requested_route=requested_route,
            fallback_used=fallback_used,
        )
        raise GatewayCancelledError("VISION is stopped; say or type `resume`.")
    if not check_permission(agent, "llm_completion"):
        _append_model_event(
            agent=agent,
            route=route,
            model=models[route],
            result="blocked",
            reason="LLM request permission was denied.",
            requested_route=requested_route,
            fallback_used=fallback_used,
        )
        raise GatewayError("Permission was denied for the LLM request.")

    operation_id = str(uuid.uuid4())
    if not controller.register_operation(
        operation_id,
        f"model call for {agent}",
    ):
        _append_model_event(
            agent=agent,
            route=route,
            model=models[route],
            result="cancelled",
            reason="Model request was not started because VISION is stopped.",
            requested_route=requested_route,
            fallback_used=fallback_used,
        )
        raise GatewayCancelledError("VISION is stopped; say or type `resume`.")
    try:
        with _MODEL_CALL_LOCK, LOCAL_INFERENCE_LOCK:
            if controller.event.is_set():
                raise GatewayCancelledError("Model request cancelled by the kill switch.")
            return _call_model_locked(
                route,
                messages,
                agent,
                models[route],
                controller.event,
                max_output_tokens,
                models,
                requested_route,
                fallback_used,
            )
    except GatewayCancelledError:
        _append_model_event(
            agent=agent,
            route=route,
            model=models[route],
            result="cancelled",
            reason="Model request cancelled by the kill switch.",
            requested_route=requested_route,
            fallback_used=fallback_used,
        )
        raise
    finally:
        controller.unregister_operation(operation_id)


def _call_model_locked(
    route: str,
    messages: Sequence[Mapping[str, Any]],
    agent: str,
    model: str,
    cancel_event: Event,
    max_output_tokens: int | None,
    models: dict[str, str],
    requested_route: str,
    fallback_used: bool,
) -> dict[str, Any]:
    if cancel_event.is_set():
        raise GatewayCancelledError("Model request cancelled by the kill switch.")
    budget = BudgetGuard()
    try:
        allowance = budget.check(route, output_tokens=max_output_tokens)
    except BudgetExceededError as exc:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="blocked",
            reason=str(exc),
            requested_route=requested_route,
            fallback_used=fallback_used,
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
            requested_route=requested_route,
            fallback_used=fallback_used,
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
            requested_route=requested_route,
            fallback_used=fallback_used,
        )
        raise GatewayError("Could not load LITELLM_MASTER_KEY from Credential Manager.") from exc
    if not gateway_key:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason="Gateway credential is not configured.",
            requested_route=requested_route,
            fallback_used=fallback_used,
        )
        raise GatewayError("LITELLM_MASTER_KEY is not available in Credential Manager.")

    request_payload: dict[str, Any] = {
        "model": route,
        "messages": [dict(message) for message in messages],
        "metadata": {"agent": agent},
        "max_tokens": allowance.max_output_tokens,
    }
    if allowance.provider == "ollama":
        request_payload["reasoning_effort"] = "none"

    try:
        response = _cancellable_post(
            url=GATEWAY_URL,
            headers={"Authorization": f"Bearer {gateway_key}"},
            json=request_payload,
            timeout=agent_allowance.max_time_seconds,
            cancel_event=cancel_event,
        )
    except GatewayCancelledError:
        raise
    except httpx.RequestError as exc:
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason="Gateway network request failed.",
            requested_route=requested_route,
            fallback_used=fallback_used,
        )
        raise GatewayError(f"Could not reach the LiteLLM gateway at {GATEWAY_URL}.") from exc
    if cancel_event.is_set():
        raise GatewayCancelledError("Model request cancelled by the kill switch.")

    if response.is_error:
        reason = f"LiteLLM returned HTTP {response.status_code}."
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason=reason,
            requested_route=requested_route,
            fallback_used=fallback_used,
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
            requested_route=requested_route,
            fallback_used=fallback_used,
        )
        raise GatewayError("LiteLLM returned invalid JSON.") from exc
    if not isinstance(result, dict):
        _append_model_event(
            agent=agent,
            route=route,
            model=model,
            result="error",
            reason="LiteLLM returned an unexpected response shape.",
            requested_route=requested_route,
            fallback_used=fallback_used,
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
            requested_route=requested_route,
            fallback_used=fallback_used,
        )
        if isinstance(exc, GatewayError):
            raise
        raise GatewayError("LiteLLM returned invalid usage or cost metadata.") from exc
    actual_model = result.get("model")
    if not isinstance(actual_model, str) or not actual_model:
        actual_model = model
    fallback_route = next(
        (
            candidate_route
            for candidate_route, configured_model in models.items()
            if candidate_route != route
            and actual_model in {candidate_route, configured_model}
        ),
        None,
    )
    fallback_used = fallback_used or fallback_route is not None
    _append_model_event(
        agent=agent,
        route=route,
        model=actual_model,
        result="success",
        reason="Model request completed.",
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost=cost,
        requested_route=requested_route,
        served_model=actual_model,
        fallback_used=fallback_used,
    )
    result["_vision_route"] = {
        "requested_route": requested_route,
        "served_route": fallback_route or route,
        "served_model": actual_model,
        "fallback_used": fallback_used,
    }
    return result


async def _wait_for_cancel(cancel_event: Event) -> None:
    while not cancel_event.is_set():
        await asyncio.sleep(0.05)


async def _async_cancellable_post(
    *,
    url: str,
    headers: Mapping[str, str],
    json: Mapping[str, Any],
    timeout: float,
    cancel_event: Event,
) -> httpx.Response:
    async with httpx.AsyncClient(timeout=timeout) as client:
        request = asyncio.create_task(client.post(url, headers=headers, json=json))
        cancellation = asyncio.create_task(_wait_for_cancel(cancel_event))
        done, _ = await asyncio.wait(
            {request, cancellation},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancellation in done and cancel_event.is_set():
            request.cancel()
            try:
                await request
            except asyncio.CancelledError:
                pass
            raise GatewayCancelledError("Model request cancelled by the kill switch.")
        cancellation.cancel()
        try:
            await cancellation
        except asyncio.CancelledError:
            pass
        return await request


def _cancellable_post(
    *,
    url: str,
    headers: Mapping[str, str],
    json: Mapping[str, Any],
    timeout: float,
    cancel_event: Event,
) -> httpx.Response:
    if cancel_event.is_set():
        raise GatewayCancelledError("Model request cancelled by the kill switch.")
    coroutine = _async_cancellable_post(
        url=url,
        headers=headers,
        json=json,
        timeout=timeout,
        cancel_event=cancel_event,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)

    result: Future[httpx.Response] = Future()

    def run_coroutine() -> None:
        try:
            result.set_result(asyncio.run(coroutine))
        except BaseException as exc:
            result.set_exception(exc)

    threading.Thread(
        target=run_coroutine,
        name="vision-http-request",
        daemon=True,
    ).start()
    return result.result()
