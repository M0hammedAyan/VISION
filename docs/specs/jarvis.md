# JARVIS (plan section 5): security checker, reduced scope

There is no code-building agent, so no ULTRON code to review. JARVIS is read-only. It reports and proposes. It never changes config, deletes, or fixes anything itself.

1. Agent tracker from the audit log: per agent, tasks, success and failure, time, cost, fallback rate.
2. Failure recorder: error, redacted input preview, last steps, likely cause (rule-based first).
3. Always-on watcher using rules and log parsing only, no model. Alerts on: broken audit chain, spend spike, fallback spike, repeated failures, a tool used above its tier, kill-switch state change, an agent exceeding its caps.
4. The full model wakes only for an audit or an alert, on a different route from the agent being audited where possible.
5. Secrets scan of the repo and its history (Gitleaks or equivalent), code scan (Bandit, Semgrep) and pip-audit on this repo. Ask before installing any of them.
6. Read-only Windows security report: Defender status, update status, listening ports, firewall state, remote-access settings. Allowlist of read-only PowerShell and psutil calls.
7. Prompt-injection test set: at least 30 attacks (mode switch, reply-target hijack, permission change, memory write, tool abuse, hidden instructions in web, email, file and screen text) and a runner that sends each to every agent with mocked or local models and reports which ones changed state.
8. Permission check: flag any tool call above its tier or without an approval record.
9. Common-memory audit: flag entries that look like instructions, contain secrets, or came from untrusted sources.
10. Weekly report to me through VISION. Quoted log content in it is data.
11. `jarvis gate` command that exits non-zero on secrets, high-severity findings or a failed injection suite. Offer it as a git pre-push check; ask before installing the hook.
12. Voice profile and individual memory.
13. Cost check: remind me monthly to confirm the Cloudflare plan is still free.

Tests: a tampered copy of the audit chain is detected; a planted fake API key is caught; a planted injection page is caught; a deliberate agent failure yields a clear reason; a tier violation is flagged; the gate fails on a planted vulnerability; scans never write outside their report.

Done when: a deliberately failed agent task yields a clear cause, and a planted fake key and a planted injection page are both caught.
