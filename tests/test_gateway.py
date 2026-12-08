import asyncio
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from vision.budget import BudgetAllowance, BudgetExceededError
from vision.control import KillSwitch
from vision.gateway import GatewayCancelledError, _cancellable_post, call_model


class GatewayAuditTests(unittest.TestCase):
    def setUp(self):
        self.response = Mock()
        self.response.is_error = False
        self.response.status_code = 200
        self.response.headers = {"x-litellm-response-cost": "0.001"}
        self.response.json.return_value = {
            "model": "configured-model",
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 1},
        }
        self.allowance = BudgetAllowance(
            provider="openrouter",
            spent_usd=0,
            reserved_usd=0,
            cap_usd=5,
            max_output_tokens=16,
            max_input_tokens=1000,
        )
        self.agent_allowance = SimpleNamespace(max_time_seconds=120)

    def test_cloud_call_uses_proxy_and_audits_response_cost(self):
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
            with patch("vision.gateway.check_permission", return_value=True):
                with patch("vision.gateway.BudgetGuard") as budget_class:
                    budget_class.return_value.check.return_value = self.allowance
                    budget_class.return_value.check_agent.return_value = self.agent_allowance
                    with patch("vision.gateway._cancellable_post", return_value=self.response) as post:
                        with patch("vision.gateway.append_event") as audit:
                            result = call_model(
                                "cloud",
                                [{"role": "user", "content": "Hello"}],
                                "vision",
                            )

        self.assertEqual(result["choices"][0]["message"]["content"], "OK")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "cloud")
        self.assertNotIn(
            "reasoning_effort", post.call_args.kwargs["json"]
        )
        audit.assert_called_once()
        self.assertEqual(audit.call_args.kwargs["cost"], 0.001)
        self.assertEqual(audit.call_args.kwargs["tokens_in"], 7)
        self.assertEqual(audit.call_args.kwargs["tokens_out"], 1)
        self.assertEqual(audit.call_args.kwargs["requested_route"], "cloud")
        self.assertEqual(audit.call_args.kwargs["served_model"], "configured-model")
        self.assertIs(audit.call_args.kwargs["fallback_used"], False)

    def test_cloud_fallback_is_recorded_and_returned_to_vision(self):
        local_model = "ollama_chat/qwen3.5:4b-q4_K_M"
        self.response.json.return_value["model"] = local_model
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
            with patch("vision.gateway.check_permission", return_value=True):
                with patch("vision.gateway.BudgetGuard") as budget_class:
                    budget_class.return_value.check.return_value = self.allowance
                    budget_class.return_value.check_agent.return_value = self.agent_allowance
                    with patch("vision.gateway._cancellable_post", return_value=self.response):
                        with patch("vision.gateway.append_event") as audit:
                            result = call_model(
                                "cloud",
                                [{"role": "user", "content": "Hello"}],
                                "vision",
                            )

        self.assertEqual(audit.call_args.kwargs["requested_route"], "cloud")
        self.assertEqual(audit.call_args.kwargs["served_model"], local_model)
        self.assertIs(audit.call_args.kwargs["fallback_used"], True)
        self.assertEqual(
            result["_vision_route"],
            {
                "requested_route": "cloud",
                "served_route": "local",
                "served_model": local_model,
                "fallback_used": True,
            },
        )

    def test_zero_cost_local_call_is_audited_as_zero(self):
        self.response.headers = {"x-litellm-response-cost": "8.0"}
        local_allowance = BudgetAllowance(
            provider="ollama",
            spent_usd=0,
            reserved_usd=0,
            cap_usd=0,
            max_output_tokens=16,
            max_input_tokens=1000,
        )
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
            with patch("vision.gateway.check_permission", return_value=True):
                with patch("vision.gateway.BudgetGuard") as budget_class:
                    budget_class.return_value.check.return_value = local_allowance
                    budget_class.return_value.check_agent.return_value = self.agent_allowance
                    with patch(
                        "vision.gateway._cancellable_post",
                        return_value=self.response,
                    ) as post:
                        with patch("vision.gateway.append_event") as audit:
                            call_model("local", [{"role": "user", "content": "Hello"}], "u")
        self.assertEqual(
            post.call_args.kwargs["json"]["reasoning_effort"],
            "none",
        )
        self.assertEqual(audit.call_args.kwargs["cost"], 0.0)
        self.assertEqual(audit.call_args.kwargs["route"], "local")

    def test_agent_selected_fallback_keeps_original_requested_route(self):
        local_allowance = BudgetAllowance(
            provider="ollama",
            spent_usd=0,
            reserved_usd=0,
            cap_usd=0,
            max_output_tokens=16,
            max_input_tokens=1000,
        )
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
            with patch("vision.gateway.check_permission", return_value=True):
                with patch("vision.gateway.BudgetGuard") as budget_class:
                    budget_class.return_value.check.return_value = local_allowance
                    budget_class.return_value.check_agent.return_value = self.agent_allowance
                    with patch("vision.gateway._cancellable_post", return_value=self.response):
                        with patch("vision.gateway.append_event") as audit:
                            result = call_model(
                                "local",
                                [{"role": "user", "content": "Hello"}],
                                "vision",
                                requested_route="cloud",
                            )

        self.assertEqual(audit.call_args.kwargs["route"], "local")
        self.assertEqual(audit.call_args.kwargs["requested_route"], "cloud")
        self.assertEqual(audit.call_args.kwargs["served_model"], "configured-model")
        self.assertIs(audit.call_args.kwargs["fallback_used"], True)
        self.assertEqual(result["_vision_route"]["served_route"], "local")

    def test_budget_block_is_audited_without_sending_request(self):
        with patch("vision.gateway.BudgetGuard") as budget_class:
            budget_class.return_value.check.side_effect = BudgetExceededError("cap reached")
            with patch("vision.gateway.check_permission", return_value=True):
                with patch("vision.gateway._cancellable_post") as post:
                    with patch("vision.gateway.append_event") as audit:
                        with self.assertRaisesRegex(BudgetExceededError, "cap reached"):
                            call_model("cloud", [{"role": "user", "content": "Hello"}], "u")
        post.assert_not_called()
        self.assertEqual(audit.call_args.kwargs["result"], "blocked")
        self.assertEqual(audit.call_args.kwargs["requested_route"], "cloud")
        self.assertEqual(audit.call_args.kwargs["served_model"], "openrouter/google/gemma-4-26b-a4b-it:free")
        self.assertIs(audit.call_args.kwargs["fallback_used"], False)

    def test_gateway_config_has_cloud_local_routes_and_fallback(self):
        config_path = Path(__file__).parents[1] / "config.yaml"
        with config_path.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        routes = {route["model_name"] for route in config["model_list"]}
        self.assertEqual(routes, {"cloud", "nemotron", "local"})
        configured_models = {
            route["model_name"]: route["litellm_params"]["model"]
            for route in config["model_list"]
        }
        self.assertEqual(
            configured_models["cloud"],
            "openrouter/google/gemma-4-26b-a4b-it:free",
        )
        self.assertEqual(
            configured_models["nemotron"],
            "openrouter/nvidia/nemotron-3.5-super-vl:free",
        )
        local_params = next(
            route["litellm_params"]
            for route in config["model_list"]
            if route["model_name"] == "local"
        )
        self.assertEqual(local_params["reasoning_effort"], "none")
        self.assertEqual(
            config["litellm_settings"]["fallbacks"],
            [{"cloud": ["local"]}, {"nemotron": ["local"]}],
        )
        self.assertEqual(
            config["general_settings"]["database_url"],
            "os.environ/DATABASE_URL",
        )
        self.assertIs(config["general_settings"]["store_model_in_db"], True)
        limits_path = Path(__file__).parents[1] / "config" / "limits.yaml"
        with limits_path.open("r", encoding="utf-8") as limits_file:
            limits = yaml.safe_load(limits_file)
        openrouter = limits["providers"]["openrouter"]
        self.assertEqual(set(openrouter["routes"]), {"cloud", "nemotron"})
        self.assertEqual(set(openrouter["free_routes"]), {"cloud", "nemotron"})
        self.assertEqual(openrouter["monthly_cap_usd"], 0.0)
        self.assertEqual(openrouter["default_output_tokens"], 2048)
        self.assertEqual(openrouter["max_output_tokens"], 4096)
        self.assertEqual(openrouter["input_cost_per_million_tokens_usd"], 0.0)
        self.assertEqual(openrouter["output_cost_per_million_tokens_usd"], 0.0)
        agent_limits = limits["agents"]
        self.assertEqual(
            set(agent_limits),
            {"vision", "jarvis", "friday", "edith", "dume", "u", "ultron"},
        )
        self.assertEqual(agent_limits["vision"]["max_input_tokens"], 3000)
        self.assertEqual(agent_limits["jarvis"]["max_time_seconds"], 120)
        self.assertEqual(agent_limits["ultron"]["monthly_cost_cap_usd"], 0.0)

    def test_nemotron_free_route_uses_reported_provider_cost(self):
        response = self.response
        response.headers = {"x-litellm-response-cost": "0.0"}
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
            with patch("vision.gateway.check_permission", return_value=True):
                with patch("vision.gateway.BudgetGuard") as budget_class:
                    budget_class.return_value.check.return_value = self.allowance
                    budget_class.return_value.check_agent.return_value = self.agent_allowance
                    with patch("vision.gateway._cancellable_post", return_value=response):
                        with patch("vision.gateway.append_event") as audit:
                            call_model(
                                "nemotron",
                                [{"role": "user", "content": "Hello"}],
                                "vision",
                            )
        self.assertEqual(audit.call_args.kwargs["route"], "nemotron")
        self.assertEqual(audit.call_args.kwargs["cost"], 0.0)

    def test_cloud_retry_budget_is_checked_and_sent_to_the_proxy(self):
        allowance = BudgetAllowance(
            provider="openrouter",
            spent_usd=0,
            reserved_usd=0,
            cap_usd=5,
            max_output_tokens=4096,
            max_input_tokens=1000,
        )
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
            with patch("vision.gateway.check_permission", return_value=True):
                with patch("vision.gateway.BudgetGuard") as budget_class:
                    budget_class.return_value.check.return_value = allowance
                    budget_class.return_value.check_agent.return_value = (
                        self.agent_allowance
                    )
                    with patch(
                        "vision.gateway._cancellable_post",
                        return_value=self.response,
                    ) as post:
                        with patch("vision.gateway.append_event"):
                            call_model(
                                "cloud",
                                [{"role": "user", "content": "Hello"}],
                                "vision",
                                max_output_tokens=4096,
                            )

        budget_class.return_value.check.assert_called_once_with(
            "cloud",
            output_tokens=4096,
        )
        self.assertEqual(post.call_args.kwargs["json"]["max_tokens"], 4096)

    def test_oversized_model_input_is_blocked_before_network_request(self):
        allowance = BudgetAllowance(
            provider="ollama",
            spent_usd=0,
            reserved_usd=0,
            cap_usd=0,
            max_output_tokens=16,
            max_input_tokens=1,
        )
        with patch("vision.gateway.BudgetGuard") as budget_class:
            budget_class.return_value.check.return_value = allowance
            with patch("vision.gateway.check_permission", return_value=True):
                with patch("vision.gateway._cancellable_post") as post:
                    with patch("vision.gateway.append_event") as audit:
                        with self.assertRaisesRegex(RuntimeError, "route cap"):
                            call_model(
                                "local",
                                [{"role": "user", "content": "This exceeds the tiny cap."}],
                                "vision",
                            )
        post.assert_not_called()
        self.assertEqual(audit.call_args.kwargs["result"], "blocked")

    def test_per_agent_input_cap_blocks_before_network_request(self):
        with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
            with patch("vision.gateway.check_permission", return_value=True):
                with patch("vision.gateway.BudgetGuard") as budget_class:
                    budget_class.return_value.check.return_value = self.allowance
                    budget_class.return_value.check_agent.side_effect = (
                        BudgetExceededError("per-agent input cap reached")
                    )
                    with patch("vision.gateway._cancellable_post") as post:
                        with patch("vision.gateway.append_event") as audit:
                            with self.assertRaisesRegex(
                                RuntimeError, "per-agent input cap"
                            ):
                                call_model(
                                    "local",
                                    [{"role": "user", "content": "Hello"}],
                                    "vision",
                                )
        post.assert_not_called()
        self.assertEqual(audit.call_args.kwargs["result"], "blocked")

    def test_in_flight_async_gateway_request_is_cancelled(self):
        request_started = Event()
        request_cancelled = Event()
        cancel_event = Event()
        failures = []

        class SlowAsyncClient:
            def __init__(self, timeout):
                self.timeout = timeout

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return False

            async def post(self, *_args, **_kwargs):
                request_started.set()
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    request_cancelled.set()
                    raise

        def send_request():
            try:
                _cancellable_post(
                    url="http://127.0.0.1:4000/v1/chat/completions",
                    headers={},
                    json={},
                    timeout=60,
                    cancel_event=cancel_event,
                )
            except BaseException as exc:
                failures.append(exc)

        with patch("vision.gateway.httpx.AsyncClient", SlowAsyncClient):
            worker = Thread(target=send_request)
            worker.start()
            self.assertTrue(request_started.wait(timeout=2))
            cancel_event.set()
            worker.join(timeout=2)

        self.assertFalse(worker.is_alive())
        self.assertTrue(request_cancelled.is_set())
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], GatewayCancelledError)

    def test_stopped_gateway_rejects_request_and_audits_cancellation(self):
        with TemporaryDirectory() as directory:
            kill_audit = Mock()
            kill_switch = KillSwitch(
                Path(directory) / "vision_kill.json",
                audit_fn=kill_audit,
            )
            kill_switch.stop("user_text")
            with patch("vision.gateway.append_event") as audit:
                with self.assertRaises(GatewayCancelledError):
                    call_model(
                        "local",
                        [{"role": "user", "content": "Hello"}],
                        "vision",
                        kill_switch=kill_switch,
                    )

        self.assertEqual(audit.call_args.kwargs["result"], "cancelled")

    def test_kill_switch_cancels_registered_model_call(self):
        with TemporaryDirectory() as directory:
            kill_audit = Mock()
            kill_switch = KillSwitch(
                Path(directory) / "vision_kill.json",
                audit_fn=kill_audit,
            )
            request_started = Event()
            failures = []

            def waiting_post(**kwargs):
                request_started.set()
                if kwargs["cancel_event"].wait(timeout=3):
                    raise GatewayCancelledError("cancelled")
                return self.response

            def send_request():
                try:
                    call_model(
                        "local",
                        [{"role": "user", "content": "Hello"}],
                        "vision",
                        kill_switch=kill_switch,
                    )
                except BaseException as exc:
                    failures.append(exc)

            with patch.dict(os.environ, {"LITELLM_MASTER_KEY": "test-key"}):
                with patch("vision.gateway.check_permission", return_value=True):
                    with patch("vision.gateway.BudgetGuard") as budget_class:
                        budget_class.return_value.check.return_value = self.allowance
                        budget_class.return_value.check_agent.return_value = (
                            self.agent_allowance
                        )
                        with patch(
                            "vision.gateway._cancellable_post",
                            side_effect=waiting_post,
                        ):
                            with patch("vision.gateway.append_event") as audit:
                                worker = Thread(target=send_request)
                                worker.start()
                                self.assertTrue(request_started.wait(timeout=2))
                                deadline = time.monotonic() + 2
                                while (
                                    not kill_switch.active_operations()
                                    and time.monotonic() < deadline
                                ):
                                    time.sleep(0.01)
                                kill_switch.stop("user_text")
                                worker.join(timeout=2)

            self.assertFalse(worker.is_alive())
            self.assertEqual(len(failures), 1)
            self.assertIsInstance(failures[0], GatewayCancelledError)
            self.assertEqual(kill_switch.active_operations(), ())
            self.assertIn(
                "model call for vision",
                next(
                    call.kwargs["reason"]
                    for call in kill_audit.call_args_list
                    if call.kwargs["result"] == "success"
                ),
            )


if __name__ == "__main__":
    unittest.main()
