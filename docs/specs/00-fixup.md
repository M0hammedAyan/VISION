# 00 Fix-up (before FRIDAY)

1. Restore the clean-pass sensitivity_check audit in DUM-E's _route_result. Change test_write_outside_recycle_runs_only_after_explicit_approval to find the file-operation event by action name, not by position. Add a test that every routed request produces a sensitivity_check record, including clean ones.

2. Verify DUM-E against BUILD_PLAN section 2. For each item give the exact test name that proves it, or untick it. Show tests for: path escapes via "..", symlink, junction, UNC path, 8.3 short name, alternate data stream, reserved device names, drive-letter case; undo from the recycle manifest; dry-run default for more than 5 files; denied and timed-out approval blocks permanent delete; file contents never appear in audit records; content-search results pass through the sensitivity router. Add any missing test.

3. U fixes:
   a) Run the sensitivity check on the FINAL prompt sent to Cloudflare, after the improver. Test with an improver output containing a planted phone number.
   b) Mark local fallback and video items PARTIAL in BUILD_PLAN.md and untick them.
   c) Check data/u/ is gitignored. Move account_id out of tracked config into a gitignored local override or the secrets store.
   d) Store neurons as a structured audit field, not text in a reason string. Failed requests count too. Show how the daily total is computed.
   e) Check the neuron formula against the pricing docs (tile and step may be separate charges, not multiplied). Do not change it silently. Report both results.

4. Verify docs/ARCHITECTURE.md against the code. Correct every wrong statement. Add this line to the top of AGENTS.md: "Read docs/WORKFLOW.md and docs/SECURITY_RULES.md first."

Done when: selftest passes with no test weakened, every DUM-E item has a named test or is unticked, and the summary lists every protection you touched.
