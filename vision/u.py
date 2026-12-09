"""U creative agent: images, decks, and video via approval-gated cloud calls."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
import yaml

from vision.audit import append_event, read_verified_events
from vision.messages import IncomingMessage, MessageSource, is_user_source
from vision.mode import ModeTaskUnsupported
from vision.permissions import check_permission
from vision.runtime import LOCAL_INFERENCE_LOCK
from vision.secrets import SecretStoreError, get_secret
from vision.sensitivity import classify_message

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "u.yaml"
LIMITS_PATH = PROJECT_ROOT / "config" / "limits.yaml"

# Cloudflare Workers AI image endpoint template
_CF_IMAGE_URL = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}"
    "/ai/run/{model_id}"
)


class UOperationDenied(PermissionError):
    """Raised when a U operation is not authorized."""


class UOperationError(RuntimeError):
    """Raised when an authorized U operation fails."""


class NeuronBudgetExceeded(UOperationDenied):
    """Raised when the estimated neuron cost would exceed the daily cap."""


@dataclass(frozen=True)
class ImageResult:
    path: Path
    sidecar_path: Path
    neurons_estimated: float
    description: str


@dataclass(frozen=True)
class DeckResult:
    path: Path
    slide_count: int


def _load_config() -> dict[str, Any]:
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        with LIMITS_PATH.open("r", encoding="utf-8") as f:
            limits = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as exc:
        raise UOperationError("U configuration could not be read.") from exc
    if not isinstance(cfg, dict) or not isinstance(limits, dict):
        raise UOperationError("U configuration must be a mapping.")
    return cfg, limits


def _estimate_neurons(cfg: dict[str, Any], width: int, height: int) -> float:
    """Deterministic neuron estimate: tiles × (tile_neurons + steps × step_neurons)."""
    tile_neurons = float(cfg["tile_neurons"])
    step_neurons = float(cfg["step_neurons"])
    steps = int(cfg["steps"])
    tiles = math.ceil(width / 512) * math.ceil(height / 512)
    return tiles * (tile_neurons + steps * step_neurons)


def _daily_neurons_used(audit_path: Path) -> float:
    """Sum neuron costs recorded today (UTC) from the audit log.

    Reads the structured ``neurons`` field written by ``_audit_u``.
    Falls back to parsing ``reason`` only for legacy records that lack it.
    Counts *all* image_generate events (success, error, blocked) so that
    failed requests are not silently excluded from the daily budget.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    events, verification = read_verified_events(audit_path)
    if not verification.valid:
        raise UOperationError(
            f"Audit log invalid; neuron budget check failed closed: {verification.error}"
        )
    total = 0.0
    for event in events:
        if event.get("agent") != "u" or event.get("action") != "image_generate":
            continue
        event_day = event["time"][:10]
        if event_day != today:
            continue
        # Prefer the structured field; fall back to reason string for old records.
        if "neurons" in event:
            total += float(event["neurons"])
        else:
            m = re.search(r"neurons=([\d.]+)", event.get("reason", ""))
            if m:
                total += float(m.group(1))
    return total


def _check_neuron_budget(
    cfg: dict[str, Any],
    limits: dict[str, Any],
    neurons_estimated: float,
    audit_path: Path,
) -> None:
    plan = cfg.get("plan", "free")
    if plan == "free":
        daily_cap = float(cfg["daily_neuron_cap"])
        margin = float(cfg.get("neuron_cap_safety_margin", 0.90))
        effective_cap = daily_cap * margin
        used = _daily_neurons_used(audit_path)
        if used + neurons_estimated > effective_cap:
            raise NeuronBudgetExceeded(
                f"Daily neuron cap would be exceeded: "
                f"{used:.1f} used + {neurons_estimated:.1f} estimated "
                f"> {effective_cap:.1f} ({margin*100:.0f}% of {daily_cap:.0f})."
            )
    elif plan == "paid":
        cf = limits.get("providers", {}).get("cloudflare_workers_ai", {})
        try:
            monthly_cap = Decimal(str(cf["monthly_cap_usd"]))
            tile_rate = Decimal(str(cf["tile_cost_per_neuron_usd"]))
            step_rate = Decimal(str(cf["step_cost_per_neuron_usd"]))
        except (KeyError, TypeError, InvalidOperation) as exc:
            raise UOperationError(
                "Paid plan requires monthly_cap_usd and neuron rates in limits.yaml."
            ) from exc
        if monthly_cap <= 0 or tile_rate <= 0 or step_rate <= 0:
            raise UOperationError(
                "Paid plan requires positive monthly_cap_usd and positive neuron rates."
            )
    else:
        raise UOperationError(f"Unknown U plan {plan!r}; must be 'free' or 'paid'.")


def _approval_prompt(
    provider: str,
    prompt_preview: str,
    neurons_estimated: float,
    read_approval: Callable[[str], str],
) -> bool:
    """Show cost gate prompt; return True only on explicit 'y'/'yes'."""
    preview = prompt_preview[:80].replace("\n", " ")
    msg = (
        f"\nU image request:\n"
        f"  Provider : {provider}\n"
        f"  Prompt   : {preview!r}\n"
        f"  Neurons  : {neurons_estimated:.1f}\n"
        f"Approve? [y/N]: "
    )
    try:
        response = read_approval(msg)
    except (EOFError, TimeoutError):
        return False
    return response.strip().casefold() in {"y", "yes"}


def _audit_u(
    audit_fn: Callable,
    action: str,
    result: str,
    reason: str,
    *,
    cost: float = 0.0,
    neurons: float | None = None,
) -> None:
    """Append a U audit event.  Pass ``neurons`` to store it as a structured field."""
    kwargs: dict = dict(
        agent="u",
        action=action,
        route="local",
        model="u-creative",
        result=result,
        reason=reason,
        requested_route="local",
        served_model="u-creative",
        fallback_used=False,
        cost=cost,
    )
    if neurons is not None:
        kwargs["neurons"] = neurons
    audit_fn(**kwargs)


class UAgent:
    """Creative agent: images, decks, video stubs, style memory."""

    def __init__(
        self,
        memory,
        *,
        speak_fn=None,
        audit_fn: Callable = append_event,
        sensitivity_router: Callable = classify_message,
        http_post: Callable | None = None,
        read_approval: Callable[[str], str] | None = None,
        local_image_loader: Callable | None = None,
    ) -> None:
        self.agent_id = "u"
        self.memory = memory
        self.speak_fn = speak_fn
        self.audit_fn = audit_fn
        self.sensitivity_router = sensitivity_router
        # injectable for tests; real path uses httpx
        self._http_post = http_post or self._real_http_post
        # injectable for tests; real path uses permissions._read_approval
        self._read_approval = read_approval or self._default_read_approval
        # injectable for tests; real path raises (weights not downloaded)
        self._local_image_loader = local_image_loader
        self.work_delay_seconds = 0

    @staticmethod
    def _default_read_approval(prompt: str) -> str:
        from vision.permissions import _read_approval
        return _read_approval(prompt)

    @staticmethod
    def _real_http_post(url: str, headers: dict, json_body: dict, timeout: float) -> httpx.Response:
        return httpx.post(url, headers=headers, json=json_body, timeout=timeout)

    # ------------------------------------------------------------------
    # Public entry point called by TaskDispatcher
    # ------------------------------------------------------------------

    def execute(
        self,
        instruction: str,
        source: MessageSource,
        *,
        mode: str = "AUTO",
        cancel_event=None,
        timeout_seconds: float = 120,
    ) -> str | None:
        if not is_user_source(source):
            _audit_u(
                self.audit_fn,
                "u_task",
                "blocked",
                f"Blocked untrusted source={source}.",
            )
            raise UOperationDenied("U operations can only be initiated by the user.")

        text = instruction.strip()

        # Video
        if re.search(r"\bvideo\b", text, re.IGNORECASE):
            return self._video_refused(mode)

        # Deck
        deck_match = re.search(
            r"(?:build|create|make)\s+(?:a\s+)?(?:(\d+)[- ]slide\s+)?deck\b(.*)$",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if deck_match:
            slides_str = deck_match.group(1)
            rest = deck_match.group(2).strip()
            slide_count = int(slides_str) if slides_str else 5
            return self._build_deck(rest or text, slide_count, source, cancel_event)

        # Image (default)
        return self._generate_image(text, source, mode=mode, cancel_event=cancel_event)

    # ------------------------------------------------------------------
    # Video
    # ------------------------------------------------------------------

    def _video_refused(self, mode: str) -> str:
        reason = (
            "No video provider is configured. "
            "Set video_provider in config/u.yaml when a provider is chosen."
        )
        if mode == "PRIVATE":
            reason = "PRIVATE mode cannot run video tasks: no local video route is configured."
        _audit_u(self.audit_fn, "video_generate", "blocked", reason)
        return reason

    # ------------------------------------------------------------------
    # Image generation
    # ------------------------------------------------------------------

    def _generate_image(
        self,
        prompt: str,
        source: MessageSource,
        *,
        mode: str = "AUTO",
        width: int = 512,
        height: int = 512,
        cancel_event=None,
    ) -> str:
        if not check_permission("u", "image_generate"):
            _audit_u(self.audit_fn, "image_generate", "blocked", "Permission denied.")
            raise UOperationDenied("Image generation permission was denied.")

        cfg, limits = _load_config()
        audit_path = (LIMITS_PATH.parent / limits.get("audit_path", "../data/audit.jsonl")).resolve()

        # Sensitivity-route the ORIGINAL prompt before any cloud call
        decision = self.sensitivity_router(IncomingMessage(prompt, source))
        if decision.fail_closed or decision.label == "sensitive":
            _audit_u(
                self.audit_fn,
                "image_generate",
                "blocked",
                "Prompt blocked by sensitivity router.",
            )
            raise UOperationDenied("Prompt was blocked by the sensitivity router.")

        # PRIVATE mode → local only
        if mode == "PRIVATE":
            return self._local_image(prompt, cfg, source)

        neurons = _estimate_neurons(cfg, width, height)

        # Neuron budget check (fails closed on unknown cost)
        try:
            _check_neuron_budget(cfg, limits, neurons, audit_path)
        except NeuronBudgetExceeded as exc:
            _audit_u(
                self.audit_fn,
                "image_generate",
                "blocked",
                f"Neuron budget exceeded: {exc}",
                neurons=neurons,
            )
            raise

        # Paid plan always prompts; free plan auto-approves within cap
        plan = cfg.get("plan", "free")
        if plan != "free":
            approved = _approval_prompt(
                cfg.get("provider", "cloudflare_workers_ai"),
                prompt,
                neurons,
                self._read_approval,
            )
            if not approved:
                _audit_u(
                    self.audit_fn,
                    "image_generate",
                    "blocked",
                    f"User denied approval; neurons={neurons:.1f}",
                    neurons=neurons,
                )
                raise UOperationDenied("Image generation was not approved.")

        # Improve prompt via local model (best-effort; never blocks)
        improved_prompt = self._improve_prompt(prompt)

        # Sensitivity-route the FINAL (improved) prompt before sending to cloud
        final_decision = self.sensitivity_router(IncomingMessage(improved_prompt, source))
        if final_decision.fail_closed or final_decision.label == "sensitive":
            _audit_u(
                self.audit_fn,
                "image_generate",
                "blocked",
                "Improved prompt blocked by sensitivity router.",
                neurons=neurons,
            )
            raise UOperationDenied(
                "The improved prompt was blocked by the sensitivity router."
            )

        # Call provider
        return self._call_cloudflare(
            improved_prompt, cfg, limits, neurons, width, height, audit_path
        )

    def _call_cloudflare(
        self,
        prompt: str,
        cfg: dict[str, Any],
        limits: dict[str, Any],
        neurons: float,
        width: int,
        height: int,
        audit_path: Path,
    ) -> str:
        model_id = cfg.get("model_id", "").strip()
        if not model_id:
            raise UOperationError(
                "model_id must be set in config/u.yaml."
            )

        try:
            account_id = get_secret("CF_ACCOUNT_ID") or ""
            token = get_secret("CF_API_TOKEN") or ""
        except SecretStoreError as exc:
            raise UOperationError("Cloudflare credentials could not be loaded.") from exc
        if not account_id:
            raise UOperationError(
                "CF_ACCOUNT_ID is not stored. "
                "Run: python -m vision.secrets_cli set CF_ACCOUNT_ID"
            )
        if not token:
            raise UOperationError(
                "CF_API_TOKEN is not stored. "
                "Run: python -m vision.secrets_cli set CF_API_TOKEN"
            )

        url = _CF_IMAGE_URL.format(account_id=account_id, model_id=model_id)
        payload = {
            "prompt": prompt,
            "num_steps": int(cfg["steps"]),
            "width": width,
            "height": height,
        }

        _audit_u(
            self.audit_fn,
            "image_generate",
            "success",
            f"phase=started; provider=cloudflare_workers_ai",
            neurons=neurons,
        )

        started = time.monotonic()
        try:
            response = self._http_post(
                url,
                {"Authorization": f"Bearer {token}"},
                payload,
                timeout=60.0,
            )
        except httpx.RequestError as exc:
            _audit_u(
                self.audit_fn,
                "image_generate",
                "error",
                "HTTP request failed.",
                neurons=neurons,
            )
            raise UOperationError("Cloudflare image request failed.") from exc

        elapsed = time.monotonic() - started

        if response.is_error:
            _audit_u(
                self.audit_fn,
                "image_generate",
                "error",
                f"HTTP {response.status_code}.",
                neurons=neurons,
            )
            raise UOperationError(
                f"Cloudflare returned HTTP {response.status_code}."
            )

        # Response is raw PNG bytes
        image_bytes = response.content
        if not image_bytes:
            _audit_u(
                self.audit_fn,
                "image_generate",
                "error",
                "Empty response.",
                neurons=neurons,
            )
            raise UOperationError("Cloudflare returned an empty image response.")

        result = self._save_image(image_bytes, prompt, cfg, neurons, elapsed)

        _audit_u(
            self.audit_fn,
            "image_generate",
            "success",
            f"phase=completed; elapsed={elapsed:.1f}s; file={result.path.name}",
            neurons=neurons,
        )
        return (
            f"Image saved: {result.path}\n"
            f"Neurons used (estimated): {result.neurons_estimated:.1f}\n"
            f"Sidecar: {result.sidecar_path}"
        )

    def _save_image(
        self,
        image_bytes: bytes,
        prompt: str,
        cfg: dict[str, Any],
        neurons: float,
        elapsed: float,
    ) -> ImageResult:
        output_folder = (
            PROJECT_ROOT / cfg.get("output_folder", "data/u/images")
        ).resolve()
        output_folder.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        uid = uuid.uuid4().hex[:8]
        image_path = output_folder / f"{stamp}-{uid}.png"
        sidecar_path = image_path.with_suffix(cfg.get("sidecar_extension", ".json"))

        image_path.write_bytes(image_bytes)

        sidecar = {
            "prompt": prompt,
            "provider": cfg.get("provider", "cloudflare_workers_ai"),
            "model": cfg.get("model_id", ""),
            "route": "cloud",
            "neurons_estimated": neurons,
            "elapsed_seconds": round(elapsed, 2),
            "time_utc": stamp,
            "description": prompt[:120],
        }
        sidecar_path.write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return ImageResult(image_path, sidecar_path, neurons, prompt[:120])

    # ------------------------------------------------------------------
    # Prompt improver (local model, best-effort)
    # ------------------------------------------------------------------

    def _improve_prompt(self, prompt: str) -> str:
        if not check_permission("u", "prompt_improve"):
            return prompt
        try:
            from vision.gateway import GatewayError, call_model
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a concise image-prompt writer. "
                        "Improve the user's prompt for a text-to-image model. "
                        "Output only the improved prompt, no explanation."
                    ),
                },
                {"role": "user", "content": prompt},
            ]
            with LOCAL_INFERENCE_LOCK:
                response = call_model("local", messages, "u")
            content = response["choices"][0]["message"]["content"].strip()
            if content:
                return content
        except Exception:  # noqa: BLE001 — best-effort; never blocks image generation
            pass
        return prompt

    # ------------------------------------------------------------------
    # Local image fallback (stub; real weights downloaded manually)
    # ------------------------------------------------------------------

    def _local_image(self, prompt: str, cfg: dict[str, Any], source: MessageSource) -> str:
        if not check_permission("u", "image_generate_local"):
            _audit_u(
                self.audit_fn,
                "image_generate_local",
                "blocked",
                "Local image permission denied.",
            )
            raise UOperationDenied("Local image generation permission was denied.")

        if self._local_image_loader is not None:
            # Test or real loader injected
            image_bytes = self._local_image_loader(prompt)
            cfg_loaded, _ = _load_config()
            result = self._save_image(image_bytes, prompt, cfg_loaded, 0.0, 0.0)
            _audit_u(
                self.audit_fn,
                "image_generate_local",
                "success",
                f"phase=completed; file={result.path.name}",
            )
            return f"Local image saved: {result.path}\nSidecar: {result.sidecar_path}"

        _audit_u(
            self.audit_fn,
            "image_generate_local",
            "blocked",
            "Local image model weights not available; download SDXL-Turbo weights first.",
        )
        raise UOperationError(
            "Local image model weights are not installed. "
            "Download SDXL-Turbo weights to data/u/models/ first "
            "(torch and diffusers must be installed separately)."
        )

    # ------------------------------------------------------------------
    # Deck builder
    # ------------------------------------------------------------------

    def _build_deck(
        self,
        outline_text: str,
        slide_count: int,
        source: MessageSource,
        cancel_event=None,
    ) -> str:
        if not check_permission("u", "deck_build"):
            _audit_u(self.audit_fn, "deck_build", "blocked", "Permission denied.")
            raise UOperationDenied("Deck build permission was denied.")

        _, limits = _load_config()
        u_limits = limits.get("agents", {}).get("u", {})
        max_slides = int(u_limits.get("max_deck_slides", 20))
        slide_count = min(slide_count, max_slides)

        try:
            from pptx import Presentation
            from pptx.util import Inches, Pt
        except ImportError as exc:
            raise UOperationError(
                "python-pptx is not installed. Run: pip install python-pptx"
            ) from exc

        lines = [ln.strip() for ln in outline_text.splitlines() if ln.strip()]
        # Build one slide per non-empty line, up to slide_count; pad with blanks
        slides_content: list[tuple[str, str]] = []
        for line in lines[:slide_count]:
            parts = line.split(":", 1)
            title = parts[0].strip()
            body = parts[1].strip() if len(parts) > 1 else ""
            slides_content.append((title, body))
        while len(slides_content) < slide_count:
            slides_content.append((f"Slide {len(slides_content) + 1}", ""))

        prs = Presentation()
        title_layout = prs.slide_layouts[0]
        content_layout = prs.slide_layouts[1]

        for index, (title, body) in enumerate(slides_content):
            layout = title_layout if index == 0 else content_layout
            slide = prs.slides.add_slide(layout)
            placeholders = {ph.placeholder_format.idx: ph for ph in slide.placeholders}
            if 0 in placeholders:
                placeholders[0].text = title
            if 1 in placeholders and body:
                placeholders[1].text = body

        # Sources slide
        sources_slide = prs.slides.add_slide(content_layout)
        src_phs = {ph.placeholder_format.idx: ph for ph in sources_slide.placeholders}
        if 0 in src_phs:
            src_phs[0].text = "Sources"
        if 1 in src_phs:
            src_phs[1].text = "Add your sources here."

        output_folder = (PROJECT_ROOT / "data" / "u" / "decks").resolve()
        output_folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        deck_path = output_folder / f"{stamp}-deck.pptx"
        prs.save(str(deck_path))

        actual_slides = len(prs.slides)
        _audit_u(
            self.audit_fn,
            "deck_build",
            "success",
            f"slides={actual_slides}; file={deck_path.name}",
        )
        return f"Deck saved: {deck_path} ({actual_slides} slides including sources)"

    # ------------------------------------------------------------------
    # Style memory helpers
    # ------------------------------------------------------------------

    def remember_style(self, text: str, source: MessageSource) -> str:
        if not is_user_source(source):
            raise PermissionError("Only user messages can save U style memory.")
        if not text.strip():
            raise ValueError("Style memory text cannot be empty.")
        return self.memory.remember("u", f"Style: {text.strip()}", namespace="u")

    def search_style_memory(self, query: str) -> list:
        return self.memory.search_memory("u", query)

    def speak(self, text: str) -> None:
        if self.speak_fn is not None:
            self.speak_fn("u", text)
