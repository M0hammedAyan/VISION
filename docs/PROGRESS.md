# Progress tracker

Updated by the agent after every task. I review the diff.

## NEXT
Do docs/specs/00-fixup.md. Then stop and send the paste-back summary.
After it passes: docs/specs/friday.md, then jarvis.md, then edith.md, then integration.md. One at a time.

## Status (as of 2026-12-09, from audit reports and agent summaries; verify)
| Part | State |
|---|---|
| Foundation | Built. NOT proven: no real cloud call ever confirmed. gateway_check --require-cloud not yet run by me |
| VISION | Code built, 169+ tests pass. Plan ticks not recorded earlier |
| DUM-E | Built. Needs verification against the Windows path-escape and undo tests. A sensitivity audit was removed to pass a test and must be restored |
| U | Images via Cloudflare and decks built. Local fallback is a stub. Video is a stub. Section 3 is PARTIAL |
| FRIDAY | Not started |
| JARVIS | Not started (reduced scope, read-only) |
| EDITH | Not started (optional, highest privacy risk) |
| ULTRON | Removed from scope |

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
