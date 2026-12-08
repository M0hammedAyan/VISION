# Project VISION

VISION is a local-first foundation for a personal multi-agent AI. This stage implements the VISION orchestrator and five deterministic stub agents; the other agents remain unimplemented.

## Requirements

- Windows 11 with Python 3.11 or 3.12
- Ollama with `qwen3.5:4b-q4_K_M` available
- A virtual environment and packages from `requirements.txt`

## Initial setup

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If `.venv` already exists, activate it rather than recreating it. Secrets are stored in Windows Credential Manager; each `set` command prompts without echoing the secret.

### LiteLLM Admin UI database

The LiteLLM Admin UI is optional and requires a running PostgreSQL server. The proxy starts with the database and Admin UI disabled when `DATABASE_URL` is absent. To enable them, create a dedicated PostgreSQL role and database named `litellm`, then store the connection URL and a stable salt key in Windows Credential Manager:

```powershell
python -m vision.secrets_cli set DATABASE_URL
python -m vision.secrets_cli set LITELLM_SALT_KEY
python -m vision.secrets_cli set LITELLM_MASTER_KEY
```

For `DATABASE_URL`, enter `postgresql://litellm:<password>@127.0.0.1:5432/litellm`, replacing `<password>` with the role password. Use a URL-safe password or percent-encode reserved characters. Generate a long random `LITELLM_SALT_KEY` and keep it unchanged; LiteLLM uses it to protect credentials saved through the UI. The proxy loads these values at startup, and `config.yaml` references environment-variable names only. Check that the values are present without displaying them using `python -m vision.secrets_cli check DATABASE_URL` (and the same command for the other secret names).

## Run

Start the local gateway with `.\scripts\start_gateway.ps1`. The local route uses Ollama; LiteLLM disables thinking on local requests with `reasoning_effort="none"`, which its Ollama adapter maps to `think=false`. `cloud` routes to OpenRouter's free Gemma 4 variant, and `nemotron` is a second free OpenRouter route. Both fall back to local Ollama. Zero caps and rates are allowed only for routes explicitly listed in `config/limits.yaml` under `free_routes`; other non-local routes need positive monthly caps and input/output rates. To run the foundation checks:

```powershell
python -m vision.selftest
```

The standard self-test runs the offline unit tests and verifies the config and audit chain. It does not send model requests. For real routed requests through the running proxy, store both credentials with `python -m vision.secrets_cli set LITELLM_MASTER_KEY` and `python -m vision.secrets_cli set OPENROUTER_API_KEY`, then run `python -m vision.selftest --live`; this makes one local, one Gemma, and one Nemotron call. The `:free` model variants have zero token pricing but are rate-limited and their availability can change.

The local-only prompt-injection integration test is skipped by default. After the local gateway and model are available, run `python -m vision.selftest --local-integration`; it uses a mocked search result and sends no cloud requests. This option cannot be combined with `--live`.

PostgreSQL and the LiteLLM Admin UI are enabled when both `DATABASE_URL` and `LITELLM_SALT_KEY` are stored. If `DATABASE_URL` is absent, the proxy starts without the database or UI; if a salt key is set in that case, startup warns that it is unused. If `DATABASE_URL` is set but the salt key is missing, startup stops and names the missing credential. The temporary database-free gateway config is ignored by Git and deleted when LiteLLM exits. Use `python -m vision.secrets_cli delete <SECRET_NAME>` to remove one credential from Windows Credential Manager without displaying its value. Run `python -m vision.gateway_check` to check proxy reachability, credentials, authentication, and tiny requests on the local and configured OpenRouter routes. Add `--require-cloud` to fail when a configured cloud route was served by its local fallback. The command never prints credential values, but cloud-route checks send real provider requests and may be rate-limited.

Run the text-first VISION agent with `python -m vision.agent`; add `--voice` to use push-to-talk and speech playback. Type `/exit` to stop. Use `/status` to see the current mode, reply target, last reply route/model, kill-switch state, and pending proposal count. Ask “Which model are you using?” for the last reply’s route and model. If the Windows stop hotkey is unavailable, VISION warns and continues; the text or voice stop command remains available. Cloud replies start with a 2,048-token budget and retry once up to 4,096 tokens only when the response is empty due to a token limit; if still empty, VISION answers locally and says so. Sensitivity classification and briefings use the local route. If a gateway call fails, VISION reports the issue, writes a message-free audit event, and keeps the chat running. Long-term memory is saved only with explicit commands such as `/remember goal: ...`, `/remember project: ...`, and `/remember preference: ...`. Each incoming message is tagged with its source; only user text and voice can issue these commands.

Say or type `Vision, stop everything` to persistently stop VISION and cancel active stub/model work; on Windows, `Ctrl+Alt+S` does the same. VISION reports what was active, and no new work starts until you say or type `resume`. The stopped flag is stored in ignored `data\vision_kill.json`.

Use `/task <instruction>` to send a request to a specialist. JARVIS, FRIDAY, EDITH, and U remain deterministic test stubs; DUM-E supports the approval-gated file operations below. VISION routes security reporting to JARVIS, research to FRIDAY, explanations to EDITH, organization and file operations to DUM-E, and creative tasks to U. Together with VISION these make six agents. The project has no code-building agent.

DUM-E is restricted to the authorized roots in `config/dume.yaml` (default: `data\dume`). Use `DUM-E, permanently delete "<path>"` for permanent file deletion, or `DUM-E, write to "<path>" :: <content>` to write a file. Permanent deletion and writes outside the configured recycle folder require explicit approval; the approval prompt denies on timeout after 30 seconds. Directories cannot be permanently deleted, and file paths or contents are omitted from DUM-E audit entries.

Address an agent with `<Name>, ...`, `<Name>: ...`, `hey <Name> ...`, or `ask <Name> to ...`. Longer agent names also accept `<Name> ...` without punctuation; for U, use punctuation or `hey`/`ask` so ordinary “thank u” text is not routed. The selected agent remains the reply target until `respond to VISION`. Stub answers are labeled `(test stub)`. Untrusted agent or external messages cannot change the reply target.

Ask `Vision, give me my briefing`, `tech news`, or `market news` for a sourced briefing. DDGS supplies keyless search excerpts, which are tagged `source=external` and summarized on the local model only; uncited claims are omitted. Sources include titles, domains, URLs, and retrieval time. Market summaries contain factual reporting only, not investment advice. PRIVATE mode refuses web briefings because search requires an external service. No live search or model call is made by the offline self-test.

Memory commands are user-only: ask `Vision, what does FRIDAY remember about research?` to search that agent's private namespace; run `/memory review` to list pending common-memory proposals; use `/memory approve <id>` or `/memory reject <id>` to decide one. Share or revoke one item with `share <memory-id> with <agent>` and `revoke <memory-id> from <agent>`; sharing uses the configured approval tier.

VISION starts in `AUTO` mode. Say or type `Vision, go private`, `use cloud`, or `auto mode` to change it; changes are persisted in ignored `data\vision_session.json` and confirmed in text (and spoken when `--voice` is enabled). `PRIVATE` always uses local inference. `AUTO` and `CLOUD` may send public requests or requests with redacted personal entities to OpenRouter; sensitive, uncertain, and unredactable requests stay local. Cloud prompts omit prior history and stored memories.

The local sensitivity rules read contact names from `config/contacts.yaml`; the tracked template is empty by default. Add only names you want VISION to classify as personal.

If those rules find no entities, VISION asks the local model for a strict `public`, `personal`, or `sensitive` label. Classifier errors or unclear output fail closed to local handling. Audit entries record the label and route, never the input text or matched values.

Local inference is serialized so the gateway and voice engine do not run local models concurrently. Whisper runs on CPU (`small`, int8); Ollama remains configured to use one model. See [docs/benchmarks.md](docs/benchmarks.md) for the recorded Qwen3.5 4B Q4_K_M measurement.

## Voice

Install the voice dependencies with `python -m pip install -r requirements.txt`, then download the configured Piper model files with `.\scripts\download_voices.ps1`. The first `listen()` call downloads faster-whisper's `small` model into ignored `data\whisper\`. Press and hold Space to record, then release to transcribe. `listen(audio_path=...)` transcribes an existing recording. Both speech operations are audited without storing speech text.

`config/voices.yaml` maps each agent to its own medium-quality Piper voice: vision—Lessac, jarvis—Ryan, friday—Amy, edith—HFC Female, dume—HFC Male, and u—Kristin. Per-agent speed and pitch settings are applied locally. Piper's Python package provides Windows x64 wheels; if its install fails on this machine, use the official Piper release binary instead.

## Permissions

`config/permissions.yaml` maps tools per agent to `auto`, `logged`, or `approval`. `vision.permissions.check_permission(agent, tool)` returns whether the action may proceed; approval-tier actions require an explicit `y` response and default to denial if no interactive input is available. Unknown agents and tools default to `approval`. Each permission decision is written to the hash-chained audit log. Gateway, STT, and TTS entry points enforce their configured tiers; new tool integrations should call this middleware before execution.

## Spending limits

`config/limits.yaml` sets a strict $0.00 UTC-month cap for both OpenRouter free routes and local Ollama, plus per-agent input-token, task/request-time, and monthly-cost caps. VISION is capped at 3,000 input tokens; each stub at 1,500; every agent has a 120-second limit and a $0.00 monthly cost cap. The dispatcher checks the task's token estimate, known stub duration, and reserved cost before dispatch; the gateway checks serialized prompt size before sending and applies the agent's timeout. The `agent_dispatch` permission tier is checked and audited for each task. Provider-reported costs are still recorded and can block later calls if nonzero. Budget checks fail closed if the audit chain is invalid.

## Audit log

Model calls and tool/permission actions are appended to `data/audit.jsonl`. Each JSONL record is linked to the preceding record by SHA-256; verify the chain with:

```powershell
python -m vision.audit verify
```

Audit records contain metadata and short reasons, never prompts or API key values.

## Layout

- `vision/` — Python infrastructure package
- `config/` — permissions, limits, and voice profiles
- `data/` — local databases and audit records (ignored by Git)
- `tests/` — foundation tests
- `docs/` — setup and benchmark documentation
- `scripts/` — Windows startup helpers
