"""Tests for the U creative agent."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from vision.u import (
    NeuronBudgetExceeded,
    UAgent,
    UOperationDenied,
    UOperationError,
    _check_neuron_budget,
    _estimate_neurons,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent(
    *,
    http_post=None,
    read_approval=None,
    local_image_loader=None,
    audit_fn=None,
    sensitivity_router=None,
):
    from vision.sensitivity import SensitivityDecision

    memory = Mock()
    memory.remember.return_value = "mem-id-1"
    memory.search_memory.return_value = []

    if sensitivity_router is None:
        sensitivity_router = Mock(
            return_value=SensitivityDecision("public", (), "test", "local", False)
        )

    return UAgent(
        memory,
        audit_fn=audit_fn or Mock(),
        sensitivity_router=sensitivity_router,
        http_post=http_post,
        read_approval=read_approval,
        local_image_loader=local_image_loader,
    )


def _fake_png() -> bytes:
    # Minimal valid PNG header (8 bytes) + IHDR chunk stub
    return (
        b"\x89PNG\r\n\x1a\n"
        b"\x00\x00\x00\rIHDR"
        b"\x00\x00\x02\x00\x00\x00\x02\x00"
        b"\x08\x02\x00\x00\x00"
        b"\x00\x00\x00\x00"
    )


def _fake_http_ok(url, headers, json_body, timeout):
    import httpx
    return httpx.Response(200, content=_fake_png())


def _fake_http_error(url, headers, json_body, timeout):
    import httpx
    return httpx.Response(403, content=b"Forbidden")


# ---------------------------------------------------------------------------
# Neuron estimation
# ---------------------------------------------------------------------------

class NeuronEstimationTests(unittest.TestCase):
    def _cfg(self):
        return {"tile_neurons": 4.80, "step_neurons": 9.60, "steps": 4}

    def test_single_tile_512x512(self):
        neurons = _estimate_neurons(self._cfg(), 512, 512)
        # 1 tile × (4.80 + 4 × 9.60) = 1 × 43.20 = 43.20
        self.assertAlmostEqual(neurons, 43.20, places=2)

    def test_four_tiles_1024x1024(self):
        neurons = _estimate_neurons(self._cfg(), 1024, 1024)
        # 4 tiles × 43.20 = 172.80
        self.assertAlmostEqual(neurons, 172.80, places=2)


# ---------------------------------------------------------------------------
# Neuron budget guard
# ---------------------------------------------------------------------------

class NeuronBudgetTests(unittest.TestCase):
    def _cfg(self, plan="free"):
        return {
            "plan": plan,
            "tile_neurons": 4.80,
            "step_neurons": 9.60,
            "steps": 4,
            "daily_neuron_cap": 10000,
            "neuron_cap_safety_margin": 0.90,
        }

    def _limits(self):
        return {
            "providers": {
                "cloudflare_workers_ai": {
                    "monthly_cap_usd": 5.00,
                    "tile_cost_per_neuron_usd": 0.0000110,
                    "step_cost_per_neuron_usd": 0.0000110,
                }
            }
        }

    def test_free_plan_within_cap_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "audit.jsonl"
            # No prior usage → should pass
            _check_neuron_budget(self._cfg(), self._limits(), 43.20, audit)

    def test_free_plan_cap_exceeded_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "audit.jsonl"
            with self.assertRaises(NeuronBudgetExceeded):
                _check_neuron_budget(self._cfg(), self._limits(), 9001.0, audit)

    def test_paid_plan_missing_rates_raises(self):
        cfg = self._cfg(plan="paid")
        limits = {"providers": {"cloudflare_workers_ai": {"monthly_cap_usd": 0.00}}}
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "audit.jsonl"
            with self.assertRaises(UOperationError):
                _check_neuron_budget(cfg, limits, 43.20, audit)

    def test_paid_plan_zero_cap_raises(self):
        cfg = self._cfg(plan="paid")
        limits = {
            "providers": {
                "cloudflare_workers_ai": {
                    "monthly_cap_usd": 0.00,
                    "tile_cost_per_neuron_usd": 0.0000110,
                    "step_cost_per_neuron_usd": 0.0000110,
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "audit.jsonl"
            with self.assertRaises(UOperationError):
                _check_neuron_budget(cfg, limits, 43.20, audit)

    def test_unknown_plan_raises(self):
        cfg = self._cfg(plan="enterprise")
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "audit.jsonl"
            with self.assertRaises(UOperationError):
                _check_neuron_budget(cfg, self._limits(), 43.20, audit)


# ---------------------------------------------------------------------------
# Image generation — approval and permission gates
# ---------------------------------------------------------------------------

class ImageGenerationGateTests(unittest.TestCase):
    def test_permission_denied_blocks_image(self):
        agent = _make_agent(http_post=_fake_http_ok)
        with patch("vision.u.check_permission", return_value=False):
            with self.assertRaises(UOperationDenied):
                agent._generate_image("a poster", "user_text")

    def test_sensitivity_blocked_prompt_raises(self):
        from vision.sensitivity import SensitivityDecision
        blocked_router = Mock(
            return_value=SensitivityDecision("sensitive", (), "test", "local", False)
        )
        agent = _make_agent(sensitivity_router=blocked_router)
        with patch("vision.u.check_permission", return_value=True):
            with self.assertRaises(UOperationDenied):
                agent._generate_image("secret password=abc123", "user_text")

    def test_neuron_cap_exceeded_blocks_image(self):
        agent = _make_agent(http_post=_fake_http_ok)
        with patch("vision.u.check_permission", return_value=True):
            with patch("vision.u._check_neuron_budget", side_effect=NeuronBudgetExceeded("cap")):
                with self.assertRaises(NeuronBudgetExceeded):
                    agent._generate_image("a poster", "user_text")

    def test_denied_approval_on_paid_plan_blocks_image(self):
        agent = _make_agent(
            http_post=_fake_http_ok,
            read_approval=lambda _: "no",
        )
        with patch("vision.u.check_permission", return_value=True):
            with patch("vision.u._load_config") as mock_cfg:
                mock_cfg.return_value = (
                    {
                        "plan": "paid",
                        "tile_neurons": 4.80,
                        "step_neurons": 9.60,
                        "steps": 4,
                        "provider": "cloudflare_workers_ai",
                        "account_id": "acct",
                        "model_id": "@cf/test",
                        "output_folder": "data/u/images",
                        "sidecar_extension": ".json",
                    },
                    {
                        "providers": {
                            "cloudflare_workers_ai": {
                                "monthly_cap_usd": 5.00,
                                "tile_cost_per_neuron_usd": 0.0000110,
                                "step_cost_per_neuron_usd": 0.0000110,
                            }
                        },
                        "audit_path": "../data/audit.jsonl",
                        "agents": {"u": {}},
                    },
                )
                with patch("vision.u._check_neuron_budget"):
                    with self.assertRaises(UOperationDenied):
                        agent._generate_image("a poster", "user_text")

    def test_timeout_approval_blocks_image(self):
        agent = _make_agent(
            http_post=_fake_http_ok,
            read_approval=Mock(side_effect=TimeoutError),
        )
        with patch("vision.u.check_permission", return_value=True):
            with patch("vision.u._load_config") as mock_cfg:
                mock_cfg.return_value = (
                    {
                        "plan": "paid",
                        "tile_neurons": 4.80,
                        "step_neurons": 9.60,
                        "steps": 4,
                        "provider": "cloudflare_workers_ai",
                        "account_id": "acct",
                        "model_id": "@cf/test",
                        "output_folder": "data/u/images",
                        "sidecar_extension": ".json",
                    },
                    {
                        "providers": {
                            "cloudflare_workers_ai": {
                                "monthly_cap_usd": 5.00,
                                "tile_cost_per_neuron_usd": 0.0000110,
                                "step_cost_per_neuron_usd": 0.0000110,
                            }
                        },
                        "audit_path": "../data/audit.jsonl",
                        "agents": {"u": {}},
                    },
                )
                with patch("vision.u._check_neuron_budget"):
                    with self.assertRaises(UOperationDenied):
                        agent._generate_image("a poster", "user_text")


# ---------------------------------------------------------------------------
# Image generation — sidecar written
# ---------------------------------------------------------------------------

class ImageSidecarTests(unittest.TestCase):
    def test_sidecar_is_written_with_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(http_post=_fake_http_ok)
            cfg = {
                "plan": "free",
                "tile_neurons": 4.80,
                "step_neurons": 9.60,
                "steps": 4,
                "daily_neuron_cap": 10000,
                "neuron_cap_safety_margin": 0.90,
                "provider": "cloudflare_workers_ai",
                "account_id": "acct123",
                "model_id": "@cf/black-forest-labs/flux-1-schnell",
                "output_folder": tmp,
                "sidecar_extension": ".json",
            }
            limits = {
                "providers": {
                    "cloudflare_workers_ai": {
                        "monthly_cap_usd": 0.00,
                        "tile_cost_per_neuron_usd": 0.0000110,
                        "step_cost_per_neuron_usd": 0.0000110,
                    }
                },
                "audit_path": "../data/audit.jsonl",
                "agents": {"u": {}},
            }
            with patch("vision.u.check_permission", return_value=True):
                with patch("vision.u._load_config", return_value=(cfg, limits)):
                    with patch("vision.u._check_neuron_budget"):
                        with patch("vision.u.get_secret", side_effect=lambda name: {"CF_API_TOKEN": "fake-token", "CF_ACCOUNT_ID": "acct123"}.get(name)):
                            with patch.object(agent, "_improve_prompt", return_value="a poster"):
                                agent._generate_image("a poster", "user_text")

            sidecars = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(sidecars), 1)
            data = json.loads(sidecars[0].read_text(encoding="utf-8"))
            for field in ("prompt", "provider", "model", "route", "neurons_estimated",
                          "elapsed_seconds", "time_utc", "description"):
                self.assertIn(field, data)
            self.assertEqual(data["route"], "cloud")


# ---------------------------------------------------------------------------
# PRIVATE mode
# ---------------------------------------------------------------------------

class PrivateModeTests(unittest.TestCase):
    def test_private_mode_refuses_video(self):
        agent = _make_agent()
        result = agent._video_refused("PRIVATE")
        self.assertIn("PRIVATE", result)
        self.assertIn("video", result.casefold())

    def test_private_mode_image_uses_local_model(self):
        local_called = []

        def fake_loader(prompt):
            local_called.append(prompt)
            return _fake_png()

        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(local_image_loader=fake_loader)
            cfg = {
                "plan": "free",
                "tile_neurons": 4.80,
                "step_neurons": 9.60,
                "steps": 4,
                "daily_neuron_cap": 10000,
                "neuron_cap_safety_margin": 0.90,
                "provider": "cloudflare_workers_ai",
                "account_id": "acct",
                "model_id": "@cf/test",
                "output_folder": tmp,
                "sidecar_extension": ".json",
            }
            limits = {
                "providers": {},
                "audit_path": "../data/audit.jsonl",
                "agents": {"u": {}},
            }
            with patch("vision.u.check_permission", return_value=True):
                with patch("vision.u._load_config", return_value=(cfg, limits)):
                    result = agent._generate_image("a poster", "user_text", mode="PRIVATE")

        self.assertTrue(local_called)
        self.assertIn("Local image saved", result)

    def test_private_mode_local_no_loader_raises(self):
        agent = _make_agent(local_image_loader=None)
        cfg = {
            "plan": "free",
            "tile_neurons": 4.80,
            "step_neurons": 9.60,
            "steps": 4,
            "daily_neuron_cap": 10000,
            "neuron_cap_safety_margin": 0.90,
            "provider": "cloudflare_workers_ai",
            "account_id": "acct",
            "model_id": "@cf/test",
            "output_folder": "data/u/images",
            "sidecar_extension": ".json",
        }
        limits = {"providers": {}, "audit_path": "../data/audit.jsonl", "agents": {"u": {}}}
        with patch("vision.u.check_permission", return_value=True):
            with patch("vision.u._load_config", return_value=(cfg, limits)):
                with self.assertRaises(UOperationError) as ctx:
                    agent._generate_image("a poster", "user_text", mode="PRIVATE")
        self.assertIn("weights", str(ctx.exception).casefold())


# ---------------------------------------------------------------------------
# Video stub
# ---------------------------------------------------------------------------

class VideoStubTests(unittest.TestCase):
    def test_video_refused_in_any_mode(self):
        agent = _make_agent()
        for mode in ("AUTO", "CLOUD", "PRIVATE"):
            result = agent._video_refused(mode)
            self.assertIsInstance(result, str)
            self.assertTrue(len(result) > 0)

    def test_execute_video_instruction_returns_refusal(self):
        agent = _make_agent()
        with patch("vision.u.check_permission", return_value=True):
            result = agent.execute("make a video of a sunset", "user_text")
        self.assertIsNotNone(result)
        self.assertIn("video", result.casefold())


# ---------------------------------------------------------------------------
# Deck builder
# ---------------------------------------------------------------------------

class DeckBuilderTests(unittest.TestCase):
    def test_deck_builds_from_outline_no_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent()
            outline = (
                "Introduction: Welcome to the project\n"
                "Problem: Current challenges\n"
                "Solution: Our approach\n"
                "Results: Key outcomes\n"
                "Conclusion: Next steps"
            )
            limits = {
                "providers": {},
                "audit_path": "../data/audit.jsonl",
                "agents": {"u": {"max_deck_slides": 20}},
            }
            with patch("vision.u.check_permission", return_value=True):
                with patch("vision.u._load_config") as mock_cfg:
                    mock_cfg.return_value = ({}, limits)
                    with patch("vision.u.PROJECT_ROOT", Path(tmp)):
                        result = agent._build_deck(outline, 5, "user_text", None)

            self.assertIn("Deck saved", result)
            self.assertIn("6 slides", result)  # 5 content + 1 sources

    def test_deck_respects_max_slides_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent()
            outline = "\n".join(f"Slide {i}: content" for i in range(1, 30))
            limits = {
                "providers": {},
                "audit_path": "../data/audit.jsonl",
                "agents": {"u": {"max_deck_slides": 10}},
            }
            with patch("vision.u.check_permission", return_value=True):
                with patch("vision.u._load_config") as mock_cfg:
                    mock_cfg.return_value = ({}, limits)
                    with patch("vision.u.PROJECT_ROOT", Path(tmp)):
                        result = agent._build_deck(outline, 25, "user_text", None)

            # max_slides=10 → 10 content + 1 sources = 11
            self.assertIn("11 slides", result)

    def test_deck_permission_denied_raises(self):
        agent = _make_agent()
        with patch("vision.u.check_permission", return_value=False):
            with self.assertRaises(UOperationDenied):
                agent._build_deck("Title: Hello", 5, "user_text", None)

    def test_deck_pptx_file_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent()
            outline = "Title: Hello\nBody: World"
            limits = {
                "providers": {},
                "audit_path": "../data/audit.jsonl",
                "agents": {"u": {"max_deck_slides": 20}},
            }
            with patch("vision.u.check_permission", return_value=True):
                with patch("vision.u._load_config") as mock_cfg:
                    mock_cfg.return_value = ({}, limits)
                    with patch("vision.u.PROJECT_ROOT", Path(tmp)):
                        agent._build_deck(outline, 5, "user_text", None)

            pptx_files = list(Path(tmp).rglob("*.pptx"))
            self.assertEqual(len(pptx_files), 1)


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

class AuditTests(unittest.TestCase):
    def test_image_generate_is_audited_with_neurons(self):
        audit_fn = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(http_post=_fake_http_ok, audit_fn=audit_fn)
            cfg = {
                "plan": "free",
                "tile_neurons": 4.80,
                "step_neurons": 9.60,
                "steps": 4,
                "daily_neuron_cap": 10000,
                "neuron_cap_safety_margin": 0.90,
                "provider": "cloudflare_workers_ai",
                "account_id": "acct123",
                "model_id": "@cf/test",
                "output_folder": tmp,
                "sidecar_extension": ".json",
            }
            limits = {
                "providers": {
                    "cloudflare_workers_ai": {
                        "monthly_cap_usd": 0.00,
                        "tile_cost_per_neuron_usd": 0.0000110,
                        "step_cost_per_neuron_usd": 0.0000110,
                    }
                },
                "audit_path": "../data/audit.jsonl",
                "agents": {"u": {}},
            }
            with patch("vision.u.check_permission", return_value=True):
                with patch("vision.u._load_config", return_value=(cfg, limits)):
                    with patch("vision.u._check_neuron_budget"):
                        with patch("vision.u.get_secret", side_effect=lambda name: {"CF_API_TOKEN": "fake-token", "CF_ACCOUNT_ID": "acct123"}.get(name)):
                            with patch.object(agent, "_improve_prompt", return_value="a poster"):
                                agent._generate_image("a poster", "user_text")

        calls = [c.kwargs for c in audit_fn.call_args_list]
        image_calls = [c for c in calls if c.get("action") == "image_generate"]
        self.assertTrue(len(image_calls) >= 2)  # started + completed
        completed = [c for c in image_calls if "completed" in c.get("reason", "")]
        self.assertTrue(completed)
        # neurons is now a structured field, not embedded in the reason string
        self.assertIn("neurons", completed[0])
        self.assertIsInstance(completed[0]["neurons"], float)
        # Audit must never contain the prompt text
        for call in image_calls:
            self.assertNotIn("a poster", call.get("reason", ""))

    def test_blocked_operation_is_audited(self):
        audit_fn = Mock()
        agent = _make_agent(audit_fn=audit_fn)
        with patch("vision.u.check_permission", return_value=False):
            with self.assertRaises(UOperationDenied):
                agent._generate_image("a poster", "user_text")
        calls = [c.kwargs for c in audit_fn.call_args_list]
        blocked = [c for c in calls if c.get("result") == "blocked"]
        self.assertTrue(blocked)

    def test_audit_records_agent_u_and_required_fields(self):
        audit_fn = Mock()
        agent = _make_agent(audit_fn=audit_fn)
        with patch("vision.u.check_permission", return_value=False):
            with self.assertRaises(UOperationDenied):
                agent._generate_image("a poster", "user_text")
        for call in audit_fn.call_args_list:
            kw = call.kwargs
            self.assertEqual(kw["agent"], "u")
            self.assertIn("requested_route", kw)
            self.assertIn("served_model", kw)
            self.assertIn("fallback_used", kw)


# ---------------------------------------------------------------------------
# Sensitivity check on final (improved) prompt
# ---------------------------------------------------------------------------

class ImprovedPromptSensitivityTests(unittest.TestCase):
    def test_improver_output_with_phone_number_is_blocked(self):
        """If the prompt improver injects a phone number the final prompt must be blocked."""
        from vision.sensitivity import SensitivityDecision

        call_count = [0]

        def router(msg):
            call_count[0] += 1
            # Block only when the phone number appears in the content
            if "555-1234" in msg.content:
                return SensitivityDecision("sensitive", (), "test", "local", False)
            return SensitivityDecision("public", (), "test", "local", False)

        agent = _make_agent(
            http_post=_fake_http_ok,
            sensitivity_router=router,
        )
        # Improver injects a phone number into the prompt
        with patch.object(agent, "_improve_prompt", return_value="a poster 555-1234"):
            with patch("vision.u.check_permission", return_value=True):
                with patch("vision.u._check_neuron_budget"):
                    with patch("vision.u._load_config") as mock_cfg:
                        mock_cfg.return_value = (
                            {
                                "plan": "free",
                                "tile_neurons": 4.80,
                                "step_neurons": 9.60,
                                "steps": 4,
                                "daily_neuron_cap": 10000,
                                "neuron_cap_safety_margin": 0.90,
                                "provider": "cloudflare_workers_ai",
                                "account_id": "acct",
                                "model_id": "@cf/test",
                                "output_folder": "data/u/images",
                                "sidecar_extension": ".json",
                            },
                            {
                                "providers": {},
                                "audit_path": "../data/audit.jsonl",
                                "agents": {"u": {}},
                            },
                        )
                        with self.assertRaises(UOperationDenied) as ctx:
                            agent._generate_image("a poster", "user_text")
        self.assertIn("improved", str(ctx.exception).casefold())
        # Router must have been called at least twice: once for original, once for improved
        self.assertGreaterEqual(call_count[0], 2)


# ---------------------------------------------------------------------------
# Structured neurons field in audit
# ---------------------------------------------------------------------------

class NeuronAuditFieldTests(unittest.TestCase):
    def test_failed_request_neurons_are_counted_in_audit(self):
        """An HTTP error must still emit an audit event with the neurons field."""
        audit_fn = Mock()
        agent = _make_agent(http_post=_fake_http_error, audit_fn=audit_fn)
        cfg = {
            "plan": "free",
            "tile_neurons": 4.80,
            "step_neurons": 9.60,
            "steps": 4,
            "daily_neuron_cap": 10000,
            "neuron_cap_safety_margin": 0.90,
            "provider": "cloudflare_workers_ai",
            "account_id": "acct",
            "model_id": "@cf/test",
            "output_folder": "data/u/images",
            "sidecar_extension": ".json",
        }
        limits = {
            "providers": {},
            "audit_path": "../data/audit.jsonl",
            "agents": {"u": {}},
        }
        with patch("vision.u.check_permission", return_value=True):
            with patch("vision.u._load_config", return_value=(cfg, limits)):
                with patch("vision.u._check_neuron_budget"):
                    with patch("vision.u.get_secret", side_effect=lambda name: {"CF_API_TOKEN": "fake-token", "CF_ACCOUNT_ID": "acct"}.get(name)):
                        with patch.object(agent, "_improve_prompt", return_value="a poster"):
                            with self.assertRaises(Exception):
                                agent._generate_image("a poster", "user_text")
        calls = [c.kwargs for c in audit_fn.call_args_list]
        error_calls = [c for c in calls if c.get("result") == "error"]
        self.assertTrue(error_calls, "Expected at least one error audit event")
        # The error event must carry the structured neurons field
        self.assertIn("neurons", error_calls[0])

    def test_neurons_stored_as_structured_field_not_only_in_reason(self):
        """Completed image_generate audit must carry neurons as a kwarg, not just in reason."""
        audit_fn = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(http_post=_fake_http_ok, audit_fn=audit_fn)
            cfg = {
                "plan": "free",
                "tile_neurons": 4.80,
                "step_neurons": 9.60,
                "steps": 4,
                "daily_neuron_cap": 10000,
                "neuron_cap_safety_margin": 0.90,
                "provider": "cloudflare_workers_ai",
                "account_id": "acct123",
                "model_id": "@cf/test",
                "output_folder": tmp,
                "sidecar_extension": ".json",
            }
            limits = {
                "providers": {},
                "audit_path": "../data/audit.jsonl",
                "agents": {"u": {}},
            }
            with patch("vision.u.check_permission", return_value=True):
                with patch("vision.u._load_config", return_value=(cfg, limits)):
                    with patch("vision.u._check_neuron_budget"):
                        with patch("vision.u.get_secret", side_effect=lambda name: {"CF_API_TOKEN": "fake-token", "CF_ACCOUNT_ID": "acct123"}.get(name)):
                            with patch.object(agent, "_improve_prompt", return_value="a poster"):
                                agent._generate_image("a poster", "user_text")
        calls = [c.kwargs for c in audit_fn.call_args_list]
        image_calls = [c for c in calls if c.get("action") == "image_generate"]
        for call in image_calls:
            self.assertIn("neurons", call, f"neurons field missing from audit call: {call}")



    def test_agent_source_cannot_trigger_image(self):
        agent = _make_agent()
        with self.assertRaises(UOperationDenied):
            agent.execute("make a poster", "agent")

    def test_external_source_cannot_trigger_image(self):
        agent = _make_agent()
        with self.assertRaises(UOperationDenied):
            agent.execute("make a poster", "external")


# ---------------------------------------------------------------------------
# Style memory
# ---------------------------------------------------------------------------

class StyleMemoryTests(unittest.TestCase):
    def test_user_can_save_style_memory(self):
        agent = _make_agent()
        agent.remember_style("minimalist flat design", "user_text")
        agent.memory.remember.assert_called_once()
        args = agent.memory.remember.call_args
        self.assertIn("Style:", args[0][1])

    def test_non_user_cannot_save_style_memory(self):
        agent = _make_agent()
        with self.assertRaises(PermissionError):
            agent.remember_style("minimalist", "agent")


if __name__ == "__main__":
    unittest.main()
