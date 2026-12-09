# Architecture

Verified against the code on 2026-12-09.

## What this is
VISION is a personal multi-agent assistant on a Windows 11 laptop (RTX 3050 6 GB VRAM, 16 GB RAM). It is also a research project: privacy-aware model routing for a personal agent. Cloud models for most work, private data stays local. Measured by routing accuracy, leakage rate, cost, latency and attack resistance.

## Agents (roles on shared models; one heavy model at a time)
- VISION: orchestrator. Plans, delegates, reports, daily briefings, reads every agent's memory.
- DUM-E: files, folders, search, automation, system info.
- U: images (Cloudflare Workers AI FLUX.1 schnell), decks (python-pptx), video (not configured; refused in all modes until a provider is set), local image fallback (stub; no weights downloaded).
- FRIDAY: messaging, scheduling, deep research, background jobs. Not yet implemented.
- JARVIS: read-only security checker, tracker, injection test runner. Not yet implemented.
- EDITH: screen and camera on demand, app control, clean-browser web. Not yet implemented.
- No coding agent. ULTRON is removed.

## Request flow
user input -> mode controller (AUTO, CLOUD, PRIVATE) -> sensitivity check (rules, then small local model, fail closed) -> redaction if needed -> dispatcher -> agent -> gateway (LiteLLM) -> model -> reply routed agent -> VISION -> me (or agent -> me in direct mode).
U calls Cloudflare directly over httpx and bypasses the LiteLLM gateway, so it writes its own audit and budget records.
The sensitivity check runs on the FINAL text that will be sent, after any rewriting (prompt improver). Every routing decision is audited, including clean passes.

## Code map
vision/: agent.py (VISION chat loop), mode.py, sensitivity.py, dispatch.py (task routing, agent registry), gateway.py (model calls), gateway_server.py, gateway_check.py (live diagnostic, --require-cloud), budget.py (provider and per-agent caps), permissions.py, audit.py (hash chain), memory.py, briefing.py, control.py (kill switch), hotkey.py (Windows hotkey registration), voice.py, messages.py (IncomingMessage, MessageSource), persona.py (persona file loader), runtime.py (LOCAL_INFERENCE_LOCK), constants.py, secrets.py, secrets_cli.py, dume.py, u.py, selftest.py.
config/: limits.yaml (caps, free_routes, agent limits), permissions.yaml (tool tiers), voices.yaml, contacts.yaml, u.yaml (Cloudflare provider config), dume.yaml (authorized roots, recycle folder), personas/vision.md. Root: config.yaml (LiteLLM routes: cloud, nemotron, local with cloud-to-local fallback).
data/ (gitignored runtime): audit.jsonl, memory.db, chroma/, vision_kill.json, u/ (generated images and decks).
tests/ and tests/agents/. Run: `.venv\Scripts\python.exe -m vision.selftest` (offline). Flags: `--live` (real providers), `--local-integration` (local model only).

## Audit record
Fields: time, agent, action, route, model, tokens_in, tokens_out, cost, result, reason, previous_hash, hash. Model calls add requested_route, served_model, fallback_used. Numbers that get summed (neurons, tokens, cost) are structured fields, not text inside a reason string. U image_generate events carry a `neurons` field. Chain verified with `python -m vision.audit verify`.

## Permission tiers
auto, logged, approval. Defined per agent and tool in config/permissions.yaml. Every tool call goes through check_permission(). Unknown agents and tools default to approval.

## Memory
Common memory (agents propose, VISION or I approve), individual memory per agent (readable by that agent and VISION), single-item grants by my command. Stored in memory.db and chroma/.

## Secrets
All secrets (API tokens, database URL, salt key, Cloudflare account ID) live in Windows Credential Manager only. Never in code, config, logs or commits. Use `python -m vision.secrets_cli set NAME`.

## Known limits
- Cloud route may fall back to local silently unless fallback_used is checked. Always check it.
- Prompt-level injection defences are not a hard boundary; mode, permission and approval changes must be code-enforced.
- Local counters estimate spend; the provider dashboard is the real limit.
- Neuron formula: tiles × (tile_neurons + steps × step_neurons). Mathematically equivalent to separate tile and step charges. Verify against the Cloudflare dashboard after the first real call.
