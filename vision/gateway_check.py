"""Diagnose local LiteLLM gateway and configured model routes."""

from __future__ import annotations

import argparse
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TextIO

import httpx
import yaml

from vision.constants import GATEWAY_HOST, GATEWAY_PORT
from vision.secrets import SecretStoreError, get_secret

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "config.yaml"
BASE_URL = f"http://{GATEWAY_HOST}:{GATEWAY_PORT}"
COMPLETIONS_URL = f"{BASE_URL}/v1/chat/completions"
SET_MASTER_KEY = "python -m vision.secrets_cli set LITELLM_MASTER_KEY"
SET_OPENROUTER_KEY = "python -m vision.secrets_cli set OPENROUTER_API_KEY"
START_GATEWAY = r".\scripts\start_gateway.ps1"
LOCAL_MODEL_FIX = "ollama pull qwen3.5:4b-q4_K_M"
LOCAL_CHECK_MAX_TOKENS = 128
CLOUD_CHECK_MAX_TOKENS = 512
CHECK_PROMPT = "What is 2 + 2?"
TOKEN_LIMIT_REACHED = "token limit reached before any visible text"
TOKEN_LIMIT_FIX = (
    "raise the check's token budget or turn thinking off for this route"
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    cause: str = ""
    fix: str = ""


def _configured_models() -> dict[str, str]:
    with CONFIG_FILE.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict) or not isinstance(config.get("model_list"), list):
        raise ValueError(f"Invalid model_list in {CONFIG_FILE}.")

    models = {}
    for model in config["model_list"]:
        if not isinstance(model, dict):
            continue
        route_name = model.get("model_name")
        params = model.get("litellm_params")
        provider_model = params.get("model") if isinstance(params, dict) else None
        if (
            isinstance(route_name, str)
            and isinstance(provider_model, str)
        ):
            models[route_name] = provider_model
    return models


def _port_reachable() -> bool:
    with socket.create_connection(
        (GATEWAY_HOST, GATEWAY_PORT),
        timeout=2,
    ):
        return True


def _request_accepted(
    method: Callable,
    url: str,
    *,
    headers: dict[str, str],
    json: dict | None = None,
) -> tuple[bool, str, str | None]:
    request_options: dict[str, object] = {"headers": headers, "timeout": 25}
    if json is not None:
        request_options["json"] = json
    try:
        response = method(url, **request_options)
    except (httpx.RequestError, ValueError) as exc:
        return False, type(exc).__name__, None
    if response.is_success:
        if json is not None and "messages" in json:
            try:
                body = response.json()
            except (TypeError, ValueError):
                return False, "invalid completion response (finish_reason=unknown)", None
            served_model = (
                body.get("model")
                if isinstance(body, dict) and isinstance(body.get("model"), str)
                else None
            )
            choices = body.get("choices") if isinstance(body, dict) else None
            choice = choices[0] if isinstance(choices, list) and choices else {}
            message = choice.get("message") if isinstance(choice, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            if _has_visible_content(content):
                return True, "", served_model
            finish_reason = (
                choice.get("finish_reason")
                if isinstance(choice, dict)
                else None
            )
            if not isinstance(finish_reason, str) or not finish_reason.strip():
                finish_reason = "unknown"
            if finish_reason == "length":
                return (
                    False,
                    f"{TOKEN_LIMIT_REACHED} (finish_reason=length)",
                    served_model,
                )
            return False, f"empty response (finish_reason={finish_reason})", served_model
        return True, "", None
    return False, f"HTTP {response.status_code}", None


def _has_visible_content(content: object) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            isinstance(part, dict)
            and isinstance(part.get("text"), str)
            and part["text"].strip()
            for part in content
        )
    return False


def _completion_payload(route: str) -> dict:
    payload = {
        "model": route,
        "messages": [{"role": "user", "content": CHECK_PROMPT}],
        "max_tokens": (
            LOCAL_CHECK_MAX_TOKENS
            if route == "local"
            else CLOUD_CHECK_MAX_TOKENS
        ),
    }
    if route == "local":
        payload["reasoning_effort"] = "none"
    return payload


def _report(result: CheckResult, output: TextIO) -> None:
    if result.passed:
        note = f" — {result.cause}" if result.cause else ""
        print(f"PASS {result.name}{note}", file=output)
    else:
        print(
            f"FAIL {result.name} — likely cause: {result.cause}\n"
            f"  Fix: {result.fix}",
            file=output,
        )


def run_checks(
    *,
    output: TextIO | None = None,
    port_probe: Callable[[], bool] | None = None,
    secret_getter: Callable[[str], str | None] | None = None,
    get_request: Callable | None = None,
    post_request: Callable | None = None,
    require_cloud: bool = False,
) -> int:
    """Run non-secret-printing reachability, authentication, and route checks."""
    output = output or sys.stdout
    port_probe = port_probe or _port_reachable
    secret_getter = secret_getter or get_secret
    get_request = get_request or httpx.get
    post_request = post_request or httpx.post
    results: list[CheckResult] = []

    try:
        reachable = port_probe()
    except OSError:
        reachable = False
    results.append(
        CheckResult(
            "gateway reachable on configured port "
            f"{GATEWAY_HOST}:{GATEWAY_PORT}",
            reachable,
            "" if reachable else "LiteLLM is not listening on its configured address.",
            START_GATEWAY,
        )
    )

    secret_store_error = False

    def read_secret(name: str) -> str | None:
        nonlocal secret_store_error
        try:
            return secret_getter(name)
        except SecretStoreError:
            secret_store_error = True
            return None

    master_key = read_secret("LITELLM_MASTER_KEY")
    master_key_present = bool(master_key)
    master_fix = f"{SET_MASTER_KEY}; {START_GATEWAY}"
    if secret_store_error:
        master_cause = "Credential Manager could not be read."
    else:
        master_cause = "LITELLM_MASTER_KEY is not available."
    results.append(
        CheckResult(
            "LITELLM_MASTER_KEY present",
            master_key_present,
            "" if master_key_present else master_cause,
            master_fix,
        )
    )

    if not reachable:
        results.append(
            CheckResult(
                "authenticated request accepted",
                False,
                "The gateway is unreachable, so authentication was not attempted.",
                START_GATEWAY,
            )
        )
    elif not master_key_present:
        results.append(
            CheckResult(
                "authenticated request accepted",
                False,
                "No master key is available to authenticate the request.",
                master_fix,
            )
        )
    else:
        accepted, detail, _ = _request_accepted(
            get_request,
            f"{BASE_URL}/v1/models",
            headers={"Authorization": f"Bearer {master_key}"},
        )
        results.append(
            CheckResult(
                "authenticated request accepted",
                accepted,
                (
                    "The gateway rejected the master key or its auth configuration "
                    f"({detail})."
                    if not accepted
                    else ""
                ),
                f"{SET_MASTER_KEY}; {START_GATEWAY}",
            )
        )

    openrouter_key = read_secret("OPENROUTER_API_KEY")
    openrouter_key_present = bool(openrouter_key)
    openrouter_cause = (
        "Credential Manager could not be read."
        if secret_store_error
        else "OPENROUTER_API_KEY is not available."
    )
    results.append(
        CheckResult(
            "OPENROUTER_API_KEY present",
            openrouter_key_present,
            "" if openrouter_key_present else openrouter_cause,
            f"{SET_OPENROUTER_KEY}; {START_GATEWAY}",
        )
    )

    try:
        configured_models = _configured_models()
    except (OSError, ValueError, yaml.YAMLError):
        configured_models = {}
        results.append(
            CheckResult(
                "cloud routes available in config",
                False,
                "The LiteLLM model configuration could not be read.",
                "code config.yaml",
            )
        )
    cloud_routes = tuple(
        route
        for route, model in configured_models.items()
        if model.startswith("openrouter/")
    )
    if not reachable:
        local_ok = False
        local_detail = "gateway prerequisite failed"
    elif not master_key_present:
        local_ok = False
        local_detail = "master-key prerequisite failed"
    else:
        local_ok, local_detail, _ = _request_accepted(
            post_request,
            COMPLETIONS_URL,
            headers={"Authorization": f"Bearer {master_key}"},
            json=_completion_payload("local"),
        )
    if local_ok:
        local_cause = ""
        local_fix = ""
    elif not reachable:
        local_cause = "The gateway is unreachable; the local request was skipped."
        local_fix = START_GATEWAY
    elif not master_key_present or local_detail in {"HTTP 401", "HTTP 403"}:
        local_cause = "The gateway master key is missing or was rejected."
        local_fix = f"{SET_MASTER_KEY}; {START_GATEWAY}"
    elif local_detail.startswith(TOKEN_LIMIT_REACHED):
        local_cause = local_detail
        local_fix = TOKEN_LIMIT_FIX
    else:
        local_cause = (
            "The proxy could not complete its Ollama local route "
            f"({local_detail})."
        )
        local_fix = f"{LOCAL_MODEL_FIX}; ollama serve"
    results.append(
        CheckResult(
            "tiny request on local route",
            local_ok,
            local_cause,
            local_fix,
        )
    )

    for route in cloud_routes:
        if not reachable:
            route_ok = False
            route_detail = "gateway prerequisite failed"
            route_served_model = None
        elif not master_key_present:
            route_ok = False
            route_detail = "master-key prerequisite failed"
            route_served_model = None
        elif not openrouter_key_present:
            route_ok = False
            route_detail = "OpenRouter-key prerequisite failed"
            route_served_model = None
        else:
            route_ok, route_detail, route_served_model = _request_accepted(
                post_request,
                COMPLETIONS_URL,
                headers={"Authorization": f"Bearer {master_key}"},
                json=_completion_payload(route),
            )
        fallback_route = next(
            (
                candidate_route
                for candidate_route, configured_model in configured_models.items()
                if candidate_route != route
                and route_served_model in {candidate_route, configured_model}
            ),
            None,
        )
        fallback_used = fallback_route is not None
        if fallback_used and require_cloud:
            route_ok = False
            route_detail = (
                f"served by fallback route {fallback_route or 'local'} "
                f"({route_served_model})"
            )
        if route_ok:
            route_cause = (
                f"served via fallback route {fallback_route} ({route_served_model})"
                if fallback_used
                else ""
            )
            route_fix = ""
        elif not reachable:
            route_cause = "The gateway is unreachable; the cloud request was skipped."
            route_fix = START_GATEWAY
        elif not master_key_present or route_detail in {"HTTP 401", "HTTP 403"}:
            route_cause = "The gateway master key is missing or was rejected."
            route_fix = f"{SET_MASTER_KEY}; {START_GATEWAY}"
        elif not openrouter_key_present:
            route_cause = "OPENROUTER_API_KEY is not available."
            route_fix = f"{SET_OPENROUTER_KEY}; {START_GATEWAY}"
        elif route_detail.startswith(TOKEN_LIMIT_REACHED):
            route_cause = route_detail
            route_fix = TOKEN_LIMIT_FIX
        elif fallback_used:
            route_cause = (
                f"Cloud route {route} was served by fallback route "
                f"{fallback_route or 'local'} ({route_served_model})."
            )
            route_fix = (
                "Check the OpenRouter credential and route availability in "
                "Credential Manager and error.log, then restart the gateway with "
                f"{START_GATEWAY}."
            )
        elif route_detail.startswith(("HTTP 429", "HTTP 5")) or route_detail in {
            "ConnectError",
            "ConnectTimeout",
            "ReadTimeout",
            "TimeoutException",
        }:
            route_cause = (
                f"OpenRouter rate-limited or temporarily unavailable for "
                f"route {route} ({route_detail})."
            )
            route_fix = "python -m vision.gateway_check"
        else:
            route_cause = (
                f"OpenRouter rejected or could not complete route {route} "
                f"({route_detail})."
            )
            route_fix = f"{SET_OPENROUTER_KEY}; {START_GATEWAY}"
        results.append(
            CheckResult(
                f"tiny request on cloud route {route}",
                route_ok,
                route_cause,
                route_fix,
            )
        )

    for result in results:
        _report(result, output)
    return 0 if all(result.passed for result in results) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cloud",
        action="store_true",
        help="fail if any cloud route was served by a fallback model",
    )
    args = parser.parse_args(argv)
    return run_checks(require_cloud=args.require_cloud)


if __name__ == "__main__":
    raise SystemExit(main())
