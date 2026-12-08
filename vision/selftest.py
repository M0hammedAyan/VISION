"""Run foundation tests and optional live gateway checks."""

from __future__ import annotations

import argparse
import os
import sys
import unittest
from pathlib import Path
from typing import Sequence

import yaml

from vision.audit import DEFAULT_AUDIT_PATH, read_verified_events, verify_audit
from vision.gateway import call_model
from vision.secrets import SecretStoreError, load_runtime_secrets

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _check_configuration() -> None:
    config_path = PROJECT_ROOT / "config.yaml"
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    routes = {
        model["model_name"]
        for model in config.get("model_list", [])
        if isinstance(model, dict) and isinstance(model.get("model_name"), str)
    }
    if routes != {"cloud", "nemotron", "local"}:
        raise RuntimeError("config.yaml must define Gemma, Nemotron, and local routes.")
    if config.get("litellm_settings", {}).get("fallbacks") != [
        {"cloud": ["local"]},
        {"nemotron": ["local"]},
    ]:
        raise RuntimeError("Cloud-to-local fallbacks are not configured.")

    for relative_path in (
        "config/limits.yaml",
        "config/permissions.yaml",
        "config/voices.yaml",
        "config/dume.yaml",
    ):
        if not (PROJECT_ROOT / relative_path).is_file():
            raise RuntimeError(f"Required configuration file is missing: {relative_path}")


def _run_unit_tests() -> bool:
    test_directory = PROJECT_ROOT / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(test_directory),
        pattern="test_*.py",
        top_level_dir=str(PROJECT_ROOT),
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


def _run_live_gateway_checks() -> None:
    try:
        load_runtime_secrets(
            required={"LITELLM_MASTER_KEY", "OPENROUTER_API_KEY"}
        )
    except SecretStoreError as exc:
        raise RuntimeError(
            "Live checks require LITELLM_MASTER_KEY and OPENROUTER_API_KEY "
            "in Windows Credential Manager."
        ) from exc

    message = [{"role": "user", "content": "Reply with the single word OK."}]
    for route in ("local", "cloud", "nemotron"):
        call_model(route, message, "vision")
    events, verification = read_verified_events(DEFAULT_AUDIT_PATH)
    if not verification.valid:
        raise RuntimeError(f"Audit verification failed: {verification.error}")
    for route in ("local", "cloud", "nemotron"):
        if not any(
            event["action"] == "llm_completion"
            and event["route"] == route
            and event["agent"] == "vision"
            and event["result"] == "success"
            for event in events
        ):
            raise RuntimeError(f"No successful audited live call was found for {route!r}.")
    print("Live gateway checks passed: Gemma, Nemotron, and local calls are audited.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument(
        "--live",
        action="store_true",
        help="Send one local, Gemma, and Nemotron request through the running gateway.",
    )
    checks.add_argument(
        "--local-integration",
        action="store_true",
        help="Also run the local-model web-injection integration test.",
    )
    args = parser.parse_args(argv)
    if args.local_integration:
        os.environ["VISION_RUN_LOCAL_INTEGRATION"] = "1"

    try:
        _check_configuration()
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        print(f"Self-test setup failed: {exc}", file=sys.stderr)
        return 1

    if not _run_unit_tests():
        return 1

    verification = verify_audit(DEFAULT_AUDIT_PATH)
    if not verification.valid:
        print(f"Audit log verification failed: {verification.error}", file=sys.stderr)
        return 1
    print(f"Audit log valid: {verification.records} record(s).")

    if args.live:
        try:
            _run_live_gateway_checks()
        except Exception as exc:
            print(f"Live gateway check failed: {exc}", file=sys.stderr)
            return 1
    else:
        print(
            "Live gateway calls were skipped. Use --live after starting the proxy "
            "and configuring both credentials."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
