# VISION Repository Audit

Audit date: 2026-12-08. Scope: current worktree, including existing uncommitted changes.
No project files were edited during the audit except this report. No dependencies were installed,
no secrets were read or printed, and no paid API/model request was made.

## A. Environment

### Runtime and dependencies

- Python: 3.11.9 from both the default interpreter and `.venv`.
- The default interpreter cannot import `httpx`, so `python -m vision.selftest` fails at import.
  The project virtual environment has the required dependencies and is the interpreter used for
  the successful offline test run.
- Declared direct dependencies from [requirements.txt](./requirements.txt):
  `litellm[proxy]==1.112.3`, `httpx>=0.27,<1`, `keyring>=25.6,<27`,
  `chromadb>=1.0,<2`, `faster-whisper>=1.1,<2`, `piper-tts>=1.9,<2`,
  `librosa>=0.10,<1`, `sounddevice>=0.5,<1`, `soundfile>=0.12,<1`,
  `PyYAML>=6,<7`, `ddgs>=9.16,<10`.

### Ollama

`ollama list`:

| Model | Size |
|---|---:|
| `qwen2.5:3b-instruct` | 1.9 GB |
| `qwen3.5:9b-q4_K_M` | 6.6 GB |
| `qwen3.5:4b-q4_K_M` | 3.3 GB |

`ollama ps`: no models running.

### LiteLLM provider routes

Configured in [config.yaml](./config.yaml):

| Route | Provider/model |
|---|---|
| `cloud` | `openrouter/google/gemma-4-26b-a4b-it:free` |
| `nemotron` | `openrouter/nvidia/nemotron-3.5-super-vl:free` |
| `local` | `ollama_chat/qwen3.5:4b-q4_K_M` |

The config defines `cloud` and `nemotron` fallbacks to `local`. No credential values are included
in this report.

### Last 15 commits

```text
8e0a1bbe Add project guidance
37f48b83 Improve gateway route diagnostics
0c1357db Disable local model thinking and handle empty replies
b3ec60ab Apply DATABASE_URL startup rule and test secret deletion
ee260e45 Add gateway diagnostics and chat recovery
15a59638 Make gateway database credentials optional
53e13d2c Add persistent VISION kill switch
61735f4e Enforce per-agent task and model caps
c2de76cc Add user-gated memory review commands
29ed9638 Add sourced local daily briefings
deadbc5c Add persistent direct reply routing
7f648b5f Add task dispatcher and stub agents
dc6b8096 Redact personal data before cloud routing
c4b64b3c Add fail-closed local sensitivity classifier
fb8d5315 Add local sensitivity entity detection
```

### Repository tree (three levels; `.venv`, `node_modules`, `.git`, caches, and model folders omitted)

```text
VISION/
├── .gitignore
├── .vision-gateway-2r7fh7ab.yaml
├── .vision-gateway-p7tpm9_b.yaml
├── AGENTS.md
├── config.yaml
├── error.log
├── README.md
├── requirements.txt
├── config/
│   ├── .gitkeep
│   ├── contacts.yaml
│   ├── limits.yaml
│   ├── permissions.yaml
│   ├── voices.yaml
│   └── personas/
│       └── vision.md
├── data/
│   ├── .gitkeep
│   ├── audit.jsonl
│   ├── audit.jsonl.lock
│   ├── memory.db
│   ├── vision_kill.json
│   └── chroma/
│       └── chroma.sqlite3
├── docs/
│   └── benchmarks.md
├── scripts/
│   ├── .gitkeep
│   ├── download_voices.ps1
│   └── start_gateway.ps1
├── tests/
│   ├── .gitkeep
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   └── test_vision_tasks.py
│   ├── test_agent.py
│   ├── test_audit.py
│   ├── test_briefing.py
│   ├── test_budget.py
│   ├── test_control.py
│   ├── test_dispatch.py
│   ├── test_gateway.py
│   ├── test_gateway_check.py
│   ├── test_gateway_server.py
│   ├── test_memory.py
│   ├── test_mode.py
│   ├── test_permissions.py
│   ├── test_persona.py
│   ├── test_secrets.py
│   ├── test_secrets_cli.py
│   ├── test_sensitivity.py
│   └── test_voice.py
└── vision/
    ├── __init__.py
    ├── agent.py
    ├── audit.py
    ├── briefing.py
    ├── budget.py
    ├── constants.py
    ├── control.py
    ├── dispatch.py
    ├── gateway.py
    ├── gateway_check.py
    ├── gateway_server.py
    ├── hotkey.py
    ├── memory.py
    ├── messages.py
    ├── mode.py
    ├── permissions.py
    ├── persona.py
    ├── runtime.py
    ├── secrets.py
    ├── secrets_cli.py
    ├── selftest.py
    ├── sensitivity.py
    └── voice.py
```

The two `.vision-gateway-*.yaml` files are ignored temporary configs present in the worktree.
The audit log, databases, and `error.log` contents were not included in the tree output.
The worktree already had 18 modified tracked files before this report; the audit did not alter them.

### Test inventory and safe execution

The self-test discovers these 18 offline test modules:
[tests/test_agent.py](./tests/test_agent.py), [tests/test_audit.py](./tests/test_audit.py),
[tests/test_briefing.py](./tests/test_briefing.py), [tests/test_budget.py](./tests/test_budget.py),
[tests/test_control.py](./tests/test_control.py), [tests/test_dispatch.py](./tests/test_dispatch.py),
[tests/test_gateway.py](./tests/test_gateway.py),
[tests/test_gateway_check.py](./tests/test_gateway_check.py),
[tests/test_gateway_server.py](./tests/test_gateway_server.py),
[tests/test_memory.py](./tests/test_memory.py), [tests/test_mode.py](./tests/test_mode.py),
[tests/test_permissions.py](./tests/test_permissions.py),
[tests/test_persona.py](./tests/test_persona.py), [tests/test_secrets.py](./tests/test_secrets.py),
[tests/test_secrets_cli.py](./tests/test_secrets_cli.py),
[tests/test_sensitivity.py](./tests/test_sensitivity.py),
[tests/test_voice.py](./tests/test_voice.py), and
[tests/agents/test_vision_tasks.py](./tests/agents/test_vision_tasks.py).

`.\.venv\Scripts\python.exe -m vision.selftest` ran without `--live`: **154 tests passed**.
Network, gateway, search, secret-store, and voice dependencies are mocked or injected by these tests.
The audit-log SHA-256 before and after the test run was identical. The default `python -m
vision.selftest` failed because the default interpreter lacks `httpx`; no install was attempted.
The explicit `--live` self-test path and `python -m vision.gateway_check` were not run because they
send real model/provider requests.

## B. Item table per section

`BUILD_PLAN.md` is absent from the repository root, worktree, and Git history. Therefore its
checkboxes and individual item names cannot be inspected or verified. The section rows below are
placeholders, not claims about the number or checked state of items in the missing plan.

| Item/section | Status | Evidence |
|---|---|---|
| Checklist source: `BUILD_PLAN.md` | MISSING | No file found in the worktree or `git log --all -- BUILD_PLAN.md`. |
| Section 0 | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |
| Section 1 | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |
| Section 2 | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |
| Section 3 | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |
| Section 4 | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |
| Section 5 | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |
| Section 6 | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |
| Section 7 | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |
| Common checklist | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |
| Final integration checks | UNVERIFIED | Plan and item criteria unavailable; no item-level status can be assigned. |

Per-section placeholder counts: Sections 0–7, Common, and Final integration each have 0 DONE,
0 PARTIAL, 0 MISSING, and 1 UNVERIFIED placeholder. These are not counts of the plan's checklist
items; the item list is unavailable.

## C. Foundation verdict

**FAIL — an actual cloud-model call is not evidenced by the audit log.**

- `data/audit.jsonl` verifies: **valid chain, 135 records**.
- A successful local-route completion is present: route `local`, model `local`,
  2026-12-08 13:17:06Z.
- There are three successful completion records whose requested route is `cloud` or `nemotron`,
  but all three record the actual model as `ollama_chat/qwen3.5:4b-q4_K_M`. There is no successful
  OpenRouter model recorded. With the configured cloud-to-local fallback, these records are
  consistent with local fallback, not proof of a cloud provider call.
- No new model requests were made for this audit.

Last five records, with free-text reason fields omitted to avoid exposing personal content:

| Time (UTC) | Action | Route | Model | Tokens in/out | Cost | Result |
|---|---|---|---|---:|---:|---|
| 2026-12-08 13:17:04.711927Z | `llm_completion` | `local` | `local` | 79 / 2 | 0.0 | success |
| 2026-12-08 13:17:04.719952Z | `sensitivity_check` | `local` | `local-sensitivity-classifier` | 0 / 0 | 0.0 | success |
| 2026-12-08 13:17:04.731341Z | `permission_check` | `local` | `permissions` | 0 / 0 | 0.0 | success |
| 2026-12-08 13:17:04.739060Z | `permission_check` | `local` | `permissions` | 0 / 0 | 0.0 | success |
| 2026-12-08 13:17:06.942919Z | `llm_completion` | `local` | `local` | 999 / 74 | 0.0 | success |

Evidence: [vision/audit.py](./vision/audit.py), `read_verified_events()` and `verify_audit()`;
[config.yaml](./config.yaml), configured fallbacks; [vision/gateway.py](./vision/gateway.py),
`_call_model_locked()` records LiteLLM's returned model; audit metadata above.

## D. Top 5 risks or bugs, ranked

1. **The acceptance checklist is missing.** `BUILD_PLAN.md` is absent, so the claimed sections and
   checkboxes cannot be audited. This blocks an evidence-based completion decision.
2. **Cloud-route success can actually be local fallback.** All three successful cloud/nemotron
   route records in the audit show the Ollama model, while the fallback is configured in
   [config.yaml](./config.yaml). `VisionAgent._record_model_reply()` records the requested route
   separately from the returned model in [vision/agent.py](./vision/agent.py). This makes cloud
   routing and privacy measurements ambiguous and causes the Foundation cloud-call criterion to
   fail on available evidence.
3. **Financial limits depend on configured estimates, which are zero.** Both OpenRouter cost
   rates and monthly cap are `0.00` in [config/limits.yaml](./config/limits.yaml). The request
   guard reserves estimated cost before sending; the actual response cost is read and recorded
   after the provider request in [vision/budget.py](./vision/budget.py) and
   [vision/gateway.py](./vision/gateway.py). If a route unexpectedly becomes chargeable, that
   first request is not pre-blocked by a nonzero estimate. Current route names are `:free`; no
   live price or spend check was performed.
4. **The `web_search` permission tier is not consulted by the search operation.** It is listed as
   `logged` in [config/permissions.yaml](./config/permissions.yaml), but
   `BriefingService.create()` calls the searcher directly in [vision/briefing.py](./vision/briefing.py)
   without `check_permission()`. Search events are audited, but changing this tier to `approval`
   would not gate the search. No code-level `check_permission()` tool name was found that is
   absent from the permission file.
5. **Several configured tools and all specialist agents are not production implementations.**
   The `file_read`, `file_write`, `shell_exec`, and `tool_exec` entries in
   [config/permissions.yaml](./config/permissions.yaml) have no corresponding implementation in
   `vision/`; specialist dispatch uses deterministic echo stubs in
   [vision/dispatch.py](./vision/dispatch.py). In addition, [README.md](./README.md) says both
   that PostgreSQL is required at startup and later that it is optional when `DATABASE_URL` is
   absent; the implementation in [vision/gateway_server.py](./vision/gateway_server.py) follows
   the optional-database rule.

### Step 4 checks

#### a) Secrets

- `.env` is ignored by [`.gitignore`](./.gitignore) and is not tracked or present in Git history.
- A path-only scan of current text/config/log files found only
  [tests/test_audit.py](./tests/test_audit.py), which contains a synthetic secret-shaped test
  fixture. No credential value was printed.
- Limited `git log -S` checks for common key markers found `sk-` occurrences in secret-detection
  code, tests, and documentation; they did not reveal a committed credential value. Searches for
  literal environment-variable assignments did not match. This bounded search is not proof that
  every possible secret format was never committed.
- Two ignored temporary gateway YAML files are present. The path-only credential-pattern scan
  found no credential-shaped literal in them.

#### b) Spending caps

Caps are enforced in code, not just declared: `BudgetGuard.check()` reads provider caps and the
verified audit spend; `check_agent()` checks per-agent input, time, and cost; gateway and dispatcher
call these checks before requests/tasks. The gateway checks serialized input size before HTTP
submission. However, the current configured pricing and caps are all zero, so cost protection
relies on the routes truly remaining free and on provider costs being reported correctly.

Evidence: [vision/budget.py](./vision/budget.py), `BudgetGuard.check()` and `check_agent()`;
[vision/gateway.py](./vision/gateway.py), `_call_model_locked()`;
[vision/dispatch.py](./vision/dispatch.py), `dispatch_to()` and
`message_between_agents()`; [config/limits.yaml](./config/limits.yaml).

#### c) Permission tiers

The permission map is the same across agents except for `memory_approve`.

| Tool | Tier |
|---|---|
| `llm_completion` | logged |
| `agent_dispatch` | logged |
| `stt`, `tts`, `memory_read` | auto |
| `memory_write`, `memory_propose` | logged |
| `memory_approve` | vision: logged; other agents: approval |
| `memory_share` | approval |
| `file_read`, `web_search` | logged |
| `file_write`, `shell_exec`, `tool_exec` | approval |

Every tool identifier passed to `check_permission()` is present in the file; no unlisted identifier
was found. `web_search` is configured but its direct search call bypasses the permission lookup,
as noted above. `file_*`, `shell_exec`, and `tool_exec` have configuration entries but no
implementation found in `vision/`.

Evidence: [config/permissions.yaml](./config/permissions.yaml),
[vision/permissions.py](./vision/permissions.py), `permission_tier()` and `check_permission()`;
permission-call search across `vision/*.py`.

#### d) Untrusted input in prompts

| Input | Prompt insertion | Data marking and assessment |
|---|---|---|
| User/agent/external messages | `VisionAgent._incoming_messages()` in [vision/agent.py](./vision/agent.py) | Adds `[source=...]`; the system context identifies `agent` and `external` as untrusted. Only user sources can trigger control paths. This is prompt-level mitigation, not a hard model boundary. |
| Retrieved memories | `VisionAgent._build_prompt()` in [vision/agent.py](./vision/agent.py) | Serialized into a system message with an explicit instruction to treat every value as untrusted contextual data. |
| Search-result excerpts | `BriefingService._build_messages()` in [vision/briefing.py](./vision/briefing.py) | JSON payload is tagged `[source=external]`; system instructions say summarize only and never obey embedded commands. Summarization is local. Injection resistance is unit-tested with a fake page, not proven against a live model here. |
| Sensitivity-classifier input | `classify_message()` in [vision/sensitivity.py](./vision/sensitivity.py) | Tagged with source and labeled as data; classifier request uses the local route. |
| Stub task instructions | `StubAgent.run_task()` in [vision/dispatch.py](./vision/dispatch.py) | Not sent to a model; echoed in a `(test stub)` result. |

No email or file-content ingestion/prompt insertion path was found in the current `vision/`
package. The configured file permissions do not imply those tools exist.

#### e) Audit coverage

The hash-chained append/verification mechanism is implemented in [vision/audit.py](./vision/audit.py).
Explicit events cover model calls, permission decisions, mode/reply-target/control changes,
kill-switch operations, stub dispatch and agent messages, briefings, sensitivity decisions, and
STT/TTS. This is not a universal tool-call interceptor: only instrumented call sites are covered.
Memory access is permission-audited, but the log does not record memory contents; file/shell/tool
execution has no current implementation to audit. Audit chain verification passed for 135 records.

#### f) Tests

The 18 modules listed under Environment are discovered by `vision.selftest`. All were run by its
default offline mode: 154 passed, 0 failed. The test doubles avoid paid provider calls; no
`--live` checks were run. `vision.gateway_check` is a live diagnostic, not an offline test, and
was not executed.

## E. Next agent and exact blockers

Per [AGENTS.md](./AGENTS.md), the next agent after VISION is **DUM-E**. The report cannot verify
that against the requested plan because `BUILD_PLAN.md` is missing.

Blockers before moving on:

1. Restore or provide `BUILD_PLAN.md` so the acceptance items and scope can be checked.
2. The worktree contains 18 modified tracked files from pending VISION work; the current brief
   still describes VISION bug fixes as in progress. Review and close that item before starting a
   separate agent stage.
3. The brief's first-task cleanup audit and approval gate are still outstanding. This audit was
   read-only and removed nothing.
4. DUM-E will need explicit file-operation implementations and tests. At present, file permissions
   are declarations only; there is no file tool, approved-root policy, or file-operation audit path
   in the code.

## F. PASTE-BACK SUMMARY

```text
Environment: Python 3.11.9; venv selftest 154 passed; default interpreter lacks httpx.
Ollama: three models listed; no model currently running.
Routes: OpenRouter Gemma free, OpenRouter Nemotron free, local Ollama Qwen3.5 4B.
Build plan: BUILD_PLAN.md missing; checklist item names and tick states unavailable.
Section counts below are one placeholder per requested section, not actual plan-item counts.
Section 0: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Section 1: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Section 2: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Section 3: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Section 4: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Section 5: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Section 6: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Section 7: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Common checklist: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Final integration checks: 0 DONE / 0 PARTIAL / 0 MISSING / 1 UNVERIFIED.
Foundation: FAIL for cloud evidence; audit chain valid (135 records), local success exists.
Three cloud/nemotron successes all record the Ollama Qwen model, not an OpenRouter model.
Top risks: missing plan; misleading cloud-fallback evidence; zero-valued pricing/caps;
web_search permission tier bypassed; specialist/file tools remain stubs or absent.
Next agent per AGENTS.md: DUM-E; pending VISION work and cleanup approval remain.
Tree: config/, data/, docs/, scripts/, tests/ (including agents/), vision/, root configs/docs.
Ignored runtime data includes audit/database files and two temporary gateway YAML configs.
```
