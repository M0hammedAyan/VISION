import io
import unittest
from unittest.mock import Mock, patch

from vision.gateway_check import (
    CHECK_PROMPT,
    CLOUD_CHECK_MAX_TOKENS,
    LOCAL_CHECK_MAX_TOKENS,
    main,
    run_checks,
)
from vision.secrets import SecretStoreError


def response(
    status_code=200,
    *,
    content="OK",
    reasoning_content=None,
    finish_reason="stop",
    model=None,
):
    result = Mock()
    result.status_code = status_code
    result.is_success = 200 <= status_code < 300
    message = {"content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    body = {
        "choices": [{"message": message, "finish_reason": finish_reason}]
    }
    if model is not None:
        body["model"] = model
    result.json.return_value = body
    return result


class GatewayCheckTests(unittest.TestCase):
    def test_all_gateway_and_route_checks_pass_without_printing_secrets(self):
        secrets = {
            "LITELLM_MASTER_KEY": "master-secret-value",
            "OPENROUTER_API_KEY": "provider-secret-value",
        }
        output = io.StringIO()
        get_request = Mock(return_value=response())
        post_request = Mock(return_value=response())

        result = run_checks(
            output=output,
            port_probe=lambda: True,
            secret_getter=secrets.get,
            get_request=get_request,
            post_request=post_request,
        )

        self.assertEqual(result, 0)
        self.assertEqual(get_request.call_count, 1)
        self.assertEqual(post_request.call_count, 3)
        route_names = {
            call.kwargs["json"]["model"]
            for call in post_request.call_args_list
        }
        self.assertEqual(route_names, {"local", "cloud", "nemotron"})
        payloads = {
            call.kwargs["json"]["model"]: call.kwargs["json"]
            for call in post_request.call_args_list
        }
        self.assertEqual(
            payloads["local"]["max_tokens"],
            LOCAL_CHECK_MAX_TOKENS,
        )
        self.assertEqual(
            payloads["cloud"]["max_tokens"],
            CLOUD_CHECK_MAX_TOKENS,
        )
        self.assertEqual(
            payloads["nemotron"]["max_tokens"],
            CLOUD_CHECK_MAX_TOKENS,
        )
        self.assertTrue(
            all(
                payload["messages"][0]["content"] == CHECK_PROMPT
                for payload in payloads.values()
            )
        )
        self.assertEqual(payloads["local"]["reasoning_effort"], "none")
        self.assertNotIn("reasoning_effort", payloads["cloud"])
        self.assertNotIn("reasoning_effort", payloads["nemotron"])
        self.assertEqual(output.getvalue().count("PASS "), 7)
        self.assertNotIn("is not available", output.getvalue())
        self.assertNotIn("not listening", output.getvalue())
        self.assertNotIn("master-secret-value", output.getvalue())
        self.assertNotIn("provider-secret-value", output.getvalue())

    def test_missing_gateway_and_credentials_print_safe_fix_commands(self):
        output = io.StringIO()
        get_request = Mock()
        post_request = Mock()

        result = run_checks(
            output=output,
            port_probe=lambda: False,
            secret_getter=lambda _name: None,
            get_request=get_request,
            post_request=post_request,
        )

        report = output.getvalue()
        self.assertEqual(result, 1)
        self.assertIn("FAIL gateway reachable", report)
        self.assertIn(r".\scripts\start_gateway.ps1", report)
        self.assertIn("python -m vision.secrets_cli set LITELLM_MASTER_KEY", report)
        self.assertIn("python -m vision.secrets_cli set OPENROUTER_API_KEY", report)
        self.assertIn("FAIL authenticated request accepted", report)
        self.assertIn("FAIL tiny request on local route", report)
        self.assertIn("FAIL tiny request on cloud route cloud", report)
        self.assertIn("FAIL tiny request on cloud route nemotron", report)
        get_request.assert_not_called()
        post_request.assert_not_called()

    def test_route_failures_report_likely_causes_and_fixes(self):
        output = io.StringIO()
        route_responses = {
            "local": response(502),
            "cloud": response(429),
            "nemotron": response(503),
        }

        def fake_post(_url, *, json, **_kwargs):
            return route_responses[json["model"]]

        result = run_checks(
            output=output,
            port_probe=lambda: True,
            secret_getter=lambda _name: "secret-value",
            get_request=Mock(return_value=response()),
            post_request=fake_post,
        )

        report = output.getvalue()
        self.assertEqual(result, 1)
        self.assertIn("Ollama local route (HTTP 502)", report)
        self.assertIn("ollama pull qwen3.5:4b-q4_K_M; ollama serve", report)
        self.assertIn(
            "OpenRouter rate-limited or temporarily unavailable for route cloud "
            "(HTTP 429)",
            report,
        )
        self.assertIn(
            "Fix: python -m vision.gateway_check",
            report,
        )
        self.assertNotIn("secret-value", report)

    def test_require_cloud_fails_when_cloud_routes_use_local_fallback(self):
        local_model = "ollama_chat/qwen3.5:4b-q4_K_M"

        def fake_post(_url, *, json, **_kwargs):
            return response(model=local_model)

        for require_cloud, expected_result in ((False, 0), (True, 1)):
            with self.subTest(require_cloud=require_cloud):
                output = io.StringIO()
                result = run_checks(
                    output=output,
                    port_probe=lambda: True,
                    secret_getter=lambda _name: "secret-value",
                    get_request=Mock(return_value=response()),
                    post_request=fake_post,
                    require_cloud=require_cloud,
                )

                report = output.getvalue()
                self.assertEqual(result, expected_result)
                self.assertEqual(
                    report.count("FAIL tiny request on cloud route"),
                    2 if require_cloud else 0,
                )
                if require_cloud:
                    self.assertIn("Cloud route cloud was served by fallback route local", report)
                else:
                    self.assertIn("served via fallback route local", report)
                self.assertNotIn("secret-value", report)

    def test_require_cloud_cli_flag_is_forwarded_to_checks(self):
        with patch("vision.gateway_check.run_checks", return_value=1) as checks:
            self.assertEqual(main(["--require-cloud"]), 1)

        checks.assert_called_once_with(require_cloud=True)

    def test_empty_or_reasoning_only_replies_fail_every_model_route(self):
        output = io.StringIO()

        result = run_checks(
            output=output,
            port_probe=lambda: True,
            secret_getter=lambda _name: "secret-value",
            get_request=Mock(return_value=response()),
            post_request=Mock(
                return_value=response(
                    content="",
                    reasoning_content="unshown reasoning",
                    finish_reason="length",
                )
            ),
        )

        report = output.getvalue()
        self.assertEqual(result, 1)
        for check_name in (
            "tiny request on local route",
            "tiny request on cloud route cloud",
            "tiny request on cloud route nemotron",
        ):
            self.assertIn(f"FAIL {check_name}", report)
        self.assertEqual(
            report.count("token limit reached before any visible text"),
            3,
        )
        self.assertEqual(report.count("finish_reason=length"), 3)
        self.assertEqual(
            report.count(
                "raise the check's token budget or turn thinking off for this route"
            ),
            3,
        )
        self.assertNotIn("ollama pull", report)
        self.assertNotIn("set OPENROUTER_API_KEY", report)
        self.assertNotIn("unshown reasoning", report)
        self.assertNotIn("secret-value", report)

    def test_credential_store_error_does_not_expose_exception_details(self):
        output = io.StringIO()

        def inaccessible_store(name):
            raise SecretStoreError(f"credential {name}: secret-value")

        result = run_checks(
            output=output,
            port_probe=lambda: True,
            secret_getter=inaccessible_store,
            get_request=Mock(),
            post_request=Mock(),
        )

        self.assertEqual(result, 1)
        self.assertIn("Credential Manager could not be read", output.getvalue())
        self.assertNotIn("secret-value", output.getvalue())


if __name__ == "__main__":
    unittest.main()
