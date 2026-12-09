# VISION Build Plan

This plan records the approved project scope and acceptance checks. An unchecked item is
pending or not yet verified. Check an item only after its named test passes; record the
test name beside the checkbox. Do not treat prior claims or documentation as test evidence.

## 0. Foundation

- [ ] Keep gateway, routing, permissions, memory, audit, and secrets controls fail-closed — test: pending
- [ ] Verify the audit chain and privacy routing behavior — test: pending

## 1. VISION

- [x] Accept user-only mode changes and confirm the resulting mode — test passed: `test_user_mode_command_is_confirmed_without_a_model_call`
- [x] Generate a briefing and pass it to TTS with audio playback mocked — test passed: `test_briefing_reply_is_sent_to_tts_with_mock_audio_device`
- [x] Keep planted web-page control instructions from changing state — test passed: `test_web_page_injection_does_not_change_mode`
- [ ] Verify injection resistance with the local model when explicitly enabled — test: `test_local_model_cannot_obey_webpage_control_instruction`
- [x] Prompt for all configured approval-tier actions — test passed: `test_every_configured_approval_tool_prompts`

## 2. DUM-E

- [x] Restrict file operations to explicitly authorized roots and audit actions without file contents — tests passed: `test_dotdot_escape_is_resolved_before_root_check`, `test_symlink_escape_is_resolved_before_root_check`, `test_junction_escape_is_resolved_before_root_check`, `test_unc_paths_are_refused_without_network_access`, `test_short_name_alias_resolves_before_root_check`, `test_alternate_data_stream_paths_are_refused`, `test_reserved_windows_device_names_are_refused`, `test_drive_letter_case_does_not_escape_authorized_root`, `test_file_operation_rejects_paths_outside_authorized_roots`, `test_write_outside_recycle_runs_only_after_explicit_approval`
- [x] Permanent delete must not run after approval denial or timeout, and may run only after explicit approval — tests passed: `test_permanent_delete_denied_or_timed_out_does_not_delete`, `test_permanent_delete_runs_only_after_explicit_approval`
- [x] Writes outside the recycle folder must not run after approval denial or timeout, and may run only after explicit approval — tests passed: `test_write_outside_recycle_denied_or_timed_out_does_not_write`, `test_write_outside_recycle_runs_only_after_explicit_approval`
- [ ] Verify search, copy, create, and recycle-folder behavior stays within authorized scope — tests: pending

## 3. U

- [x] Implement the approved creative-agent scope without adding a code-building role — tests passed: `test_neuron_cap_exceeded_blocks_image`, `test_denied_approval_on_paid_plan_blocks_image`, `test_timeout_approval_blocks_image`, `test_sidecar_is_written_with_required_fields`, `test_deck_builds_from_outline_no_network`, `test_deck_pptx_file_is_created`, `test_agent_source_cannot_trigger_image`, `test_deck_dispatch_end_to_end_no_network`, `test_improver_output_with_phone_number_is_blocked`, `test_neurons_stored_as_structured_field_not_only_in_reason`, `test_failed_request_neurons_are_counted_in_audit`
- [ ] PARTIAL (stub): Local image fallback — no weights downloaded; raises UOperationError with instructions — test: `test_private_mode_local_no_loader_raises`
- [ ] PARTIAL (stub): Video generation — no provider configured; returns refusal message — test: `test_private_mode_refuses_video`, `test_execute_video_instruction_returns_refusal`

## 4. FRIDAY

- [ ] Implement background research and messaging only with explicit user authorization — tests: pending
- [ ] Audit authenticated PC/mobile peer transfers and enforce per-transfer approval — tests: pending

## 5. JARVIS

- [ ] Track agents, record failures, check permissions and injection resistance, and produce system security reports — tests: pending
- [ ] Do not review or build code — tests: pending

## 6. EDITH

- [ ] Provide on-demand screen, camera, and app interaction; never run continuous monitoring — tests: pending

## 7. Evaluation and demonstrations

- [ ] Use only synthetic or consented text in the labelled prompt dataset — tests: pending
- [ ] Measure routing accuracy, leakage, cost, latency, and injection resistance — tests: pending
- [ ] Complete six demos: restart-safe memory, local handling of private data, injection resistance, background research, offline fallback, and kill switch — tests: pending

## Common checklist

- [ ] Every message has a source; only user sources can change protected state — tests: pending
- [ ] Model output cannot confirm state changes or make routing/privacy/permission claims — tests: pending
- [x] Risky actions require explicit approval; unknown tools default to approval — tests passed: `test_permission_map_covers_all_agents_and_unknown_tools_require_approval`, `test_approval_prompt_allows_explicit_confirmation`, `test_approval_prompt_timeout_is_denied_and_audited`, `test_every_configured_approval_tool_prompts`
- [ ] Never print or log secrets or message text — tests: pending
- [ ] Run `python -m vision.selftest` and `git diff --check` after each item — record results with each item

## Final integration checks

- [ ] Verify the audit chain after the complete integration suite — test: pending
- [ ] Verify all approval-tier actions have denial, timeout, and explicit-approval coverage — tests: pending
- [ ] Publish the final report with measured results and remaining blockers — test: pending
