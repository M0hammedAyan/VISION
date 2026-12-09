# Progress tracker

Updated by the agent after every task. I review the diff.

## NEXT
Do docs/specs/friday.md. Then stop and send the paste-back summary.
After it passes: jarvis.md, then edith.md, then integration.md. One at a time.

## Status (as of 2026-12-09)
| Part | State |
|---|---|
| Foundation | Built. NOT proven: no real cloud call ever confirmed. gateway_check --require-cloud not yet run by me |
| VISION | Code built, 169+ tests pass |
| DUM-E | Built and verified. All path-escape, undo, dry-run, audit-privacy and sensitivity tests pass |
| U | Images via Cloudflare and decks built. Local fallback is PARTIAL (stub). Video is PARTIAL (stub) |
| FRIDAY | Not started |
| JARVIS | Not started (reduced scope, read-only) |
| EDITH | Not started (optional, highest privacy risk) |
| ULTRON | Removed from scope |

## 00-fixup completed (2026-12-09)
- DUM-E sensitivity audit restored; `_route_result` now emits `action="sensitivity_check"` for all three paths including clean pass.
- `test_write_outside_recycle_runs_only_after_explicit_approval` fixed to find file-op event by `action` name.
- New DUM-E tests: sensitivity_check on every routed request, undo from manifest, dry-run default >5 files, file contents never in audit, content-search sensitivity routing.
- U: sensitivity check now runs on the final (improved) prompt. `neurons` stored as a structured audit field. Failed requests counted in daily budget. `account_id` moved to secrets store as `CF_ACCOUNT_ID`. `data/u/` gitignored.
- `docs/ARCHITECTURE.md` verified and corrected against the code.
- `docs/AGENTS.md` updated with required first line.
- 237 tests pass, 0 failures. Commit: `9b6c215f` (items 1-3), doc changes committed separately.

## Decisions
- Removed ULTRON and any coding agent.
- Image provider: Cloudflare Workers AI, flux-1-schnell, free plan, 10,000 neurons per day, 90% safety margin.
- Video provider: undecided. Video stays refused until one is configured.
- WhatsApp: not planned (no official API for personal accounts).
- Gesture recognition: not planned.
- FRIDAY phone access: Telegram bot, my chat ID only.

## Open issues
- Foundation cloud proof (silent fallback to local seen in audit).
- Neuron formula: agent multiplies steps by tiles; pricing docs may list tile and step as separate charges. Compare with the dashboard after the first real call.
- BUILD_PLAN.md ticks for DUM-E and U need named tests.

## Things I must do by hand
- [ ] Run `python -m vision.gateway_check --require-cloud` and read the output before sharing it
- [ ] Fill the Cloudflare account ID (local override) and store CF_API_TOKEN with the secrets CLI
- [ ] First real image call, then compare estimated neurons with the Cloudflare dashboard
- [ ] Stay on the Cloudflare free plan; recheck monthly
- [ ] Before FRIDAY: Telegram bot token from BotFather, my numeric chat ID, Google OAuth client for Gmail and Calendar
- [ ] Provider-side spending limits wherever any paid provider is added
