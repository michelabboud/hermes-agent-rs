# Research slice: tools-registry-execution

Source repo: `~/projects/hermes-agent` at commit `ecd19a0aa5d020d78a378e3e97d77bc98832fb47` (2026-12-10).

Provenance: read-only research slice from the max fan-out workflow. Findings cite `path:line` in the source repo. Secret values were never printed; config keys are named only.

FULL REPORT — slice tools-registry-execution (hermes-agent, Python)

## 1. Component map (building blocks)
- tools/registry.py — ToolRegistry singleton + ToolEntry + check_fn probe cache + discover_builtin_tools + tool_error/tool_result. Imports no tool file (cycle-safe).
- tools/toolsets.py — TOOLSETS static definitions, _HERMES_CORE_TOOLS, resolve/select/platform resolution. Assigns registry.core_tool_names on import.
- tools/schemas.py — import-time loader (builtins + plugins) and get_tool_definitions (model-facing list builder + memo).
- tools/calls.py — handle_function_call: the single-call pipeline (coerce, alias, hosted, bridge, connector gate, middleware, guards, execute, hooks, transform).
- agent/tool_executor.py — batch executor used by AIAgent loop: sequential/concurrent/segmented, authorization+start-order gates, deadlines, commit/persist/project pipeline.
- agent/inline_tool_executors.py — pre-registry inline table for agent-state tools.
- tools/context.py — hosted scope allowlist, interrupt bits, worker-context propagation, run_async loops, tool.progress relay, CallIds.
- tools/arg_coercion.py / arg_validation.py / schema_sanitizer.py — pre-handler argument repair, name checks, provider-schema sanitization.
- tools/deferral.py + tool_search_catalog.py — Tool Search progressive disclosure (tool_search/tool_describe/tool_call bridge, BM25 catalog, budgeted listing).
- tools/results.py — result budgets, truncation, spillover persistence, failure classification helpers.
- approval/gate.py (+ approval/context, detection/, floors) — human approval for dangerous commands, writes, plugin escalations.
- agent/tool_guardrails.py — loop/stale-repeat guardrails consulted before dispatch.
- hermes_cli/plugins.py, hermes_cli/middleware.py, hermes_cli/lifecycle.py — plugin discovery (register_tool), tool_request/tool_execution middleware, on_tool_start/post_tool_call/transform_tool_result hooks.
- tools/mcp/handlers.py + manager — MCP server discovery/registration as mcp-{server} toolsets, parked-tool revival.
- tools/connectors/ — remote connector tools behind manage_connections, batch dispatch.
- model_tools.py (root) — legacy shim re-exporting schemas/calls names until v0.27.0; nothing in-repo imports it.

Public interfaces: registry.register/deregister/dispatch/get_definitions/get_entry; schemas.get_tool_definitions; toolsets.get_toolset/resolve_toolset/_select_tool_names/_get_platform_tools; calls.handle_function_call; tool_executor.execute_tool_calls_{sequential,concurrent,segmented}; approval.check_all_command_guards/request_tool_approval/check_dangerous_command.

## 2. Workflow A — Startup discovery (trigger: first import of tools.schemas)
1. tools/schemas.py module body calls discover_builtin_tools() (registry.py:129): imports 38 modules in _TOOL_MODULES order; each module-level registry.register() populates registry. Import failure per module is logged (warning) and skipped; remaining tools still load. Safe-worker mode imports only file_tools, terminal_tool, process_manage_tool.
2. Same import then calls hermes_cli.plugins.discover_plugins() in try/except (debug log on failure): user/project/pip plugins register tools via PluginContext.register_tool -> registry.register with plugin-owner attribution.
3. MCP discovery is deliberately absent here; gateway/run.py, cli.py, tui_gateway, acp_adapter run it at startup (blocking future.result(timeout=120) froze gateway loop #16856 when done at import).
4. TOOLSET_REQUIREMENTS snapshot built once from registry (schemas.py:53).
Guard: scripts/check_tool_discovery.py (just check) AST-parses tools/ for module-level registry.register calls and diffs against _TOOL_MODULES; unlisted registering module = missing tools with no error, listed module must exist+register, package tools live in <pkg>/tool.py. Idle/error path: none — one-shot import; failure modes are skip-and-log (builtins/plugins) or deferred MCP connect later.

## 3. Workflow B — Registration (trigger: tool module import / plugin / MCP connect)
1. Tool file calls registry.register(name, toolset, schema, handler, check_fn, requires_env, is_async, emoji, max_result_size_chars, dynamic_schema_overrides, execution_timeout, compat_args, self_checked_args, deadline_floor, default_platforms).
2. Validation: schema must be dict, schema.parameters must be dict if present, else ValueError naming the tool (fail at registration, not provider 400).
3. Ownership: handler defining module via __globals__.__name__ through partials/wrappers (_callable_module) plus caller frame (_caller_module) resolve plugin namespace+profile scope; scope=None defaults to plugin scope for plugin code.
4. Collision policy under RLock: same toolset+name overwrites (MCP refresh, fixed _TOOL_MODULES order makes builtin dup deterministic); cross-toolset shadow rejected (logged REJECTED, return) unless override=True; plugin shadowing a global built-in needs override=True AND operator allow_tool_override policy else PermissionError (also for deregister of non-owned tools; mcp-* exempt).
5. ToolEntry stored in global map or profile overlay slot; _generation++ invalidates tool-defs/resolve memos. Toolset alias registration bumps generation too.
State read/written: registry maps, plugin override policy ledger, generation counter. deregister drops toolset aliases when last member removed; restore_registration is identity-CAS for plugin unload.

## 4. Workflow C — Availability probing (check_fn)
Trigger: every get_definitions/check_toolset_requirements/is_toolset_available pass.
1. No check_fn => available. Else _memo_check per pass over _check_fn_cached.
2. no_cache_check_fn or unresolved multiplex scope (CHECK_FN_CACHE_BYPASS) => uncached probe.
3. Else 30s TTL cache keyed (fn, profile scope); hit returns verdict and notes expiry into optional check_fn_verdict_window sink.
4. Miss => _call_check_fn on daemon worker (10s timeout, shared in-flight per key, contextvars copied, probe writes published back to caller):
   - True => cache True, stamp last_good/ever_good.
   - False/exception/timeout within 60s of last success => serve last-good True uncached (flake suppression), grace reuse 5s; core-tool drop after ever-good warns once per process.
   - Persistent failure => cache False; raised/timeout probes log WARNING, plain False logs INFO; UnscopedSecretError at boot (no profile scope) is expected debug fail-closed.
5. invalidate_check_fn_cache() (e.g. hermes tools enable) clears caches+ever-good+warned, bumps epoch.
Timeout path: probe thread parks timed_out; later same-key calls fail fast CheckFnTimeout without spawning another worker. Idle path: cached verdicts served without probing; read-only surfaces use get_cached_check_fn_result (never probes).

## 5. Workflow D — Building the model tool list (trigger: AIAgent init / per turn via get_tool_definitions)
1. _select_tool_names(enabled, disabled): enabled list expanded via _apply_toolset_selection/resolve_toolset (dispatcher kanban workers force-add kanban); enabled=None => union of all non-session-gated toolsets; disabled subtracted LAST (strict, #17309); disabling a hermes-* bundle/posture removes only non-core delta.
2. registry.get_definitions(selected): sorted names, check_fn filter, _definition adds name + dynamic_schema_overrides merge (failure => static fallback + warning).
3. Per-session _DYNAMIC_SCHEMA_REWRITERS rewrite/drop by available set: execute_code (sandbox list), discord/discord_admin (intent-filtered schema or drop), browser_cdp hint, browser_exec (drop without terminal; vision hint; vault note), browser_vault concrete input name, drive_preview vault note, delegate_task child-restriction trim, terminal file-tool steering hint.
4. schema_sanitizer.sanitize_tool_schemas (see §9).
5. Deferral assemble_tool_defs LAST (see §8) unless skip_tool_search_assembly (bridge catalog reads raw).
6. Hosted filter: drop names failing hosted_tool_refusal.
7. quiet_mode memo: key = scope+enabled+disabled+generation+config version+kanban flags+delegated/dispatcher flags+profile scope+check_fn epoch+hosted; FIFO cap 8; entry expires at earliest consulted check_fn verdict; shallow copy returned (callers append memory/LCM schemas); _last_resolved_tool_names updated for execute_code fallback. Non-quiet path recomputes and prints selection.
Platform pre-selection (_get_platform_tools, toolsets.py:977) feeds enabled_toolsets per platform: saved platform_toolsets list or default composite (hermes-<platform>), legacy hermes expansion, explicit-configurable vs composite reverse-mapping, _DEFAULT_OFF_TOOLSETS {spotify,discord,discord_admin,video,video_gen,x_search,a2a,kanban} stripped unless explicitly saved/platform-native, plugin toolsets by default_platforms+known lists, context_engine when engine != compressor, MCP servers merged (no_mcp sentinel disables all; explicit empty list = zero tools), agent.disabled_toolsets pruned last, recently-shipped auto-enable (currently empty set).

## 6. Workflow E — Single call dispatch (trigger: model tool_call via agent loop, execute_code RPC, MCP bridge, connector batch)
Entry tools/calls.py handle_function_call(function_name, function_args, task/session/turn ids, user_task, enabled_tools, skip flags, enabled/disabled toolsets):
1. coerce_tool_args (schema-guided repair, §9); non-dict args reset {}.
2. Legacy alias canonicalization (_LEGACY_TOOL_ALIASES: todo aliases->todo_list, cronjob->cronjob_manage, process->process_manage, tour->gui_tour, tip->show_tip).
3. hosted_tool_refusal check (deny-by-default allowlist) => tool_error.
4. Bridge handling (§8): tool_search/tool_describe answered inline; tool_call unwrapped/resolved then re-enters handle_function_call recursively with skip_* reset False so underlying tool gets full hooks/middleware; connector-batch sentinel -> dispatch_connector_batch.
5. Connector gate: manage_connections/connectors__* require manage_connections selected this session + well-formed parse_connector_name.
6. tool_request middleware (apply_tool_request_middleware) unless skipped: may rewrite args; fail-open returns originals; trace recorded.
7. Agent-loop tools {todo_list,memory,session_search,delegate_task} refused here (agent loop/inline executors own them; setup_beat similar note).
8. _pre_dispatch_guards: plugin pre_tool_call (block message => blocked result plugin_block; modified args adopted; hook exception logged, fail-open except ACP edit approval fails closed for write_file/patch) then ACP maybe_require_edit_approval.
9. on_tool_start hook (fail-open observer), read-loop counter reset for non-read/search tools.
10. _execute_tool: middleware run_tool_execution_middleware wrapping _dispatch unless skipped; _dispatch routes connector names -> dispatch_connector_call (remote gateway), parked mcp__ -> selection check + try_revive_parked_tool + re-coerce, validate_deferred_after_revival probe for bridge-unwrapped calls, device=user -> user_device dispatch, else registry.dispatch. Approval observability ContextVar bound throughout; execute_code gets turn_id+enabled_tools (expanded with deferrable reachable set when tool_call bridge live).
11. registry.dispatch (§7) runs handler.
12. post_tool_call hook with duration/status/error fields derived from result (suppressible via suppress_post_tool_call_hook contextvar for outer executors), then transform_tool_result hook (first string return wins, fail-open).
13. Any outer exception => sanitized tool_error emitted as error post hook. Output: JSON string result (or multimodal dict internally).

## 7. Workflow F — Registry dispatch + argument checks (trigger: registry.dispatch(name,args,**kwargs))
1. Hosted refusal again (defense for non-loop callers: execute_code RPC, kernel, MCP bridge, plugin dispatch_tool).
2. Unknown name => tool_error Unknown tool.
3. check_tool_args (arg_validation.py): built-in closed schema missing required (minus compat_args-present calls and self_checked_args) => refusal NOT invoked with valid list+enum choices; dynamic served schema consulted only on finding; third-party additionalProperties:false unknown keys => pre-call refusal; otherwise unknown collected.
4. _kwargs_accepted_by narrows injected kwargs (task_id/session_id/user_task/...) to handler signature (**kwargs gets all; uninspectable gets all).
5. Async handler via tools.context.run_async (persistent loop; running-loop case spawns context-propagated worker thread, 300s future timeout with in-loop cancel); sync handler called directly.
6. _normalize_handler_result: str => bound JSON error field 2048 chars; {_multimodal:True, content:list} passthrough; else handler-contract error. flag_unknown_args appends _warning to JSON-object results (deduped).
7. Exception => logger.exception with bounded text, sanitized Tool execution failed: <type>: <msg> tool_error. Handler exceptions never propagate.
Workflow G — Agent-loop batch execution (agent/tool_executor.py):
Trigger: assistant message tool_calls. _parse_tool_call canonicalizes alias, JSON-parses args (invalid => synthesized error result, not executed, invalid_tool_arguments hook), unwraps tool_call bridge with session-scope check (scoped_deferrable_names via fresh get_tool_definitions memo) + deferred validation.
Segmentation: _plan_tool_batch_segments splits ordered parallel-safe runs vs sequential barriers (_NEVER_PARALLEL_TOOLS interactive); execute_tool_calls_segmented runs segments in order, finalize (turn budget+/steer) once. Fully concurrent path: ≤8 workers (image_generate capped by image_gen.max_parallel_requests), start-order gate (120s) + authorization gate (human_wait_ceiling bound) serialize policy prompts and exclude human-wait from deadlines; per-batch deadline timeouts.tools.concurrent_batch (default 420s, env HERMES_CONCURRENT_TOOL_TIMEOUT_S legacy, deadline floored by registry deadline_floor e.g. process_manage). Sequential path: worker thread + 1s interrupt poll loop, deadline timeouts.tools.sequential_call (fallback concurrent), delegate_task/manage_connections exempt, timeout/interrupt abandon worker (daemon pool, never joined) with synthesized timeout/cancelled result + terminal hook; prepared terminal approval batches close on timeout.
Policy funnel _dispatch_authorized_once (every path): hosted -> scope_block -> plugin pre_tool_call (gate-serialized when concurrent) -> pruned-argument (compression marker) check -> guardrails.before_call -> checkpoint (_ensure_file_checkpoint for file tools) -> begin display/activity -> execute under bound_tool_progress + data-use collection + elicitation asker + worktree recording + activity heartbeat. Precedence before registry: inline executors (todo/memory/session_search first on invoke path, then memory-provider tools, then remaining inline incl. clarify/delegate_task/context-engine tools) — see InlineToolContext table §1; inline wrappers re-run hosted+coerce+arg-checks.
Commit: _commit_tool_result applies transforms, maybe_persist_tool_result spillover (§10), guardrail after_call steering notes, multimodal persistence, incremental session-DB flush before UI projection (flush failure marks _incremental_persistence_failed and skips remaining calls with per-call cancelled stubs preserving role alternation via _append_skipped_tool_results). Interrupt idle path: flag checked before each call/segment; skipped calls each get cancelled result+hook.
Error paths: scope/plugin/guardrail blocks synthesize blocked JSON + blocked post hook and never dispatch; dispatch-once violations raise RuntimeError in middleware wrapper; KeyboardInterrupt synthesizes cancelled result.

## 8. Workflow H — Tool Search deferral (trigger: get_tool_definitions assembly; model calls tool_search/tool_describe/tool_call)
Config tools.tool_search: enabled auto|on|off, threshold_pct default 5, listing auto|on|off, listing_max_tokens default 4000, search limits, defer list (curated default in config defaults incl. browser_vault/manage_connections etc.; clarify deliberately excluded).
1. classify_tools: bridge names stripped; deferrable = named in defer set OR (not core AND (mcp-* toolset OR toolset not session-GUI-gated)); core/GUI never defer unless named.
2. should_activate: any deferrable + (connections granted OR deferrable tokens > threshold% of context). Inactive => passthrough unchanged.
3. Active: build_catalog_listing_with_form within min(listing_max_tokens, threshold% ctx) budget in forms full/names/mixed/bare (tier 1 vs 2); visible tools + 3 bridge schemas (tool_search queries≤7, tool_describe names≤10, tool_call generic arguments object).
4. Catalog rebuilt statelessly from live defs on every bridge call: tool_search BM25 over name/description/toolset/source with gate-token/content-token admission; tool_describe returns concrete schemas.
5. tool_call: normalize entries (batch calls[] or legacy single; JSON-string tolerated strict=False; bridge self-call rejected; exactly one local entry else local_batch_error echoing retry shape; connectors__ may batch) -> resolve_underlying_call (global registry + session-scoped deferrable membership; parked MCP fallback; connector sentinel) -> validate_deferred_call_args: required probe first, nullable-normalized schema, external-$ref/missing-jsonschema fail-open, coerce copy then jsonschema iter_errors best_match (built-in handler-owned upper limits filtered) -> error JSON with path/constraint/parameters/hint, tool NOT invoked; else re-dispatch as real tool through full handle_function_call pipeline.
Idle path: enabled=off or under threshold => no bridge tools advertised at all (except zero-deferrable connections case force-activates tier-2 bridge).

## 9. Workflow I — Schema + argument hygiene
Sanitizer (schemas.py step, deep copy): missing/non-dict parameters => {type:object,properties:{},required:[]}; bare-string schemas => {type:X}/empty object; type arrays [X,null]=>type X+nullable, multi=>anyOf branches, all-null=>null; nullable anyOf/oneOf single-survivor collapse (+nullable hint, meta carried); same-type const unions => enum (bool≠int); property keys renamed to provider pattern with collision suffixes, required remapped+pruned to existing, legacy bool required lifted/dropped; top type forced object, top combinators stripped (Codex), $ref default stripped (Fireworks); reactive strip_pattern_and_format/strip_slash_enum only after backend rejection.
Coercion (calls.py entry + inline + parked revival): unrename sanitized keys back via registry schema (recursive, $ref-aware resolve_local_schema_ref JSON-Pointer); per-property: bare scalar for array wrapped [v] (JSON-string parsed first, null preserved), string->integer via int-first Decimal-exact (snowflake precision, inf/nan rejected), number, boolean true/false, array/object via json.loads; type-less anyOf/oneOf unions desugared to type lists unless a branch is string; nested container JSON strings normalized only where schema expects container.
Validation contrasts: builtins judged strictly (missing refused, unknown warned+run); MCP/plugin open schemas unjudged except closed additionalProperties:false refused; compat_args presence hands call to handler judgment; self_checked_args omit generic refusal.

## 10. Workflow J — Permission/approval hooks (layered, order matters)
1. Hosted scope denial (tools/context.py): allowlist {terminal,process_manage,execute_code,read_file,write_file,patch,search_files}; checked in agent funnel, handle_function_call, registry.dispatch, inline table, connector dispatch — deny-by-default for new tools.
2. Session toolset scope (bridge/scope_block, connector gate, parked-MCP selection).
3. Plugin pre_tool_call hook: block/modify/approve-escalation; modify rewrites args seen by all later layers.
4. ACP edit approval for file mutations (ContextVar-bound requester only).
5. Pruned-argument guard (compression-marker paths in effect-capable args blocked).
6. Tool guardrails (agent/tool_guardrails.py): identical-call/stale-loop caps, failure classification, halt/steer decisions before_call; after_call notes appended.
7. Handler-internal approval gates (terminal dangerous commands, sensitive writes via approval/write_approval.py): floors first — _floor_block deny rules (approvals.deny), hardline catastrophic, runtime self-delete, sudo-stdin — never bypassable by yolo/mode-off/container; then container skip (docker without host access, modal/daytona/vercel, plugin provider_flag), yolo/session/permanent allowlist (pattern scope session vs always, persisted allowlist file), unattended contexts (cron/single_query/platform modes approve|deny), smart guardian LLM (never on scan-incomplete), human prompt once/session/always/deny via CLI callback or gateway pending card (resolve_gateway_approval), timeout fail-closed, denial breaker. request_tool_approval reuses same gate for plugin rules with fail_closed_when_no_human=True.
8. Observability (non-blocking, fail-open): on_tool_start after authorization, post_tool_call terminal (exactly once; suppressed when outer executor owns it), transform_tool_result result replacement, tool.progress throttled relay (0.5s, first+final always pass). Worker threads must propagate_context_to_thread or approval callbacks silently vanish => fail-closed denial (GHSA-qg5c-hvr5-hjgr).
Config keys named only: approvals.mode/single_query_mode/cron_mode/timeout/deny, HERMES_INTERACTIVE, HERMES_GATEWAY_SESSION, plugins.entries.<id>.allow_tool_override.

## 11. Workflow K — Result handling (trigger: handler return)
1. Normalize+bounds in registry.dispatch (§7).
2. Executor commit: display failure detection, guardrail after_call, transform hook (calls path).
3. Budget: BudgetConfig.resolve_threshold pinned read_file=inf > tool_overrides > mcp_ 50k (tool_budget.mcp_result_size_chars) > registry max_result_size_chars (most tools 100k) > default 100k, min-capped by context-scaled budget (15% window/result, 30% turn, floors 8k/16k, caps 100k/200k).
4. Over-threshold: maybe_persist_tool_result writes full output to $HERMES_HOME/cache/spillover/{id}.txt (host canonical; sandbox-visible translated path probed for remote envs, else sandbox temp copy), result replaced by 1500-char preview+path pointer (_Pageable JSON/text forms, archive refs survive compaction); enforce_turn_budget truncates/skips later results per turn budget. Head/tail truncation 40/60 with single marker for terminal/execute_code/MCP text paths; tool_output.max_bytes/max_lines/max_line_length config caps.
5. Multimodal envelope {_multimodal,content[]} persisted/projected as parts; oversized raw strings trimmed after batch unwind (1M char flag).
Error/idle paths: handler exception already JSON error at dispatch; spillover write failure degrades to inline truncation; archive cleanup sweeps expired unreferenced spillover.

## 12. Built-in tool inventory by category (registration-verified; toolset in TOOLSETS may differ from register toolset for browser family)
- Web: web_search, web_extract (web_tools.py:572,578; check web api key, web_extract async, 100k).
- File: read_file, write_file, patch, search_files (file_tools.py:1501-1524; terminal-backend check; patch V4A dynamic override).
- Terminal/process: terminal (terminal_tool.py:1915), process_manage (process_manage_tool.py:111, deadline_floor).
- Code/delegation: execute_code (code_execution_tool.py:950, sandbox check, compat command/self-checked code), delegate_task (delegate_task_tool.py:271, agent-loop/inline).
- Browser: browser_exec (browser_use_cli.py:1124, toolset browser-use), browser_cdp + browser_dialog (browser_cdp_tool.py:509/browser_dialog_tool.py:97, toolset browser-cdp), browser_vault (browser_vault_tool.py:1376, no-cache check). All in core list as browser_* for browser toolset.
- Vision/media/gen: vision_analyze (async), video_analyze (async) vision_tools.py:1036,1198; image_generate image_generation_tool.py:1062 (dynamic creative schema); video_generate video_generation_tool.py:368; text_to_speech tts_tool.py:697.
- Skills/memory/todo/session: skills_list, skill_view skills_tool.py:899,931; skill_manage skill_manager_tool.py:982 (dynamic overrides, flat-shape compat); memory memory_tool.py:471; todo_list todo_tool.py:344; session_search session_search_tool.py:1200 (agent-loop/inline executors).
- Clarify/interaction: clarify clarify_tool.py:217 (inline callback).
- Cron/kanban/discord: cronjob_manage cronjob_tools.py:1319; kanban_* ×15 (show,list,complete,block,schedule,request_review,request_changes,heartbeat,comment,attach,attach_url,attachments,create,unblock,link) kanban_tools.py:1352 loop with mode-gated check_fns (orchestrator-only list/unblock); discord, discord_admin discord_tool.py:658 loop (DISCORD_BOT_TOKEN).
- Computer use: computer_use computer_use_tool.py:11.
- Desktop GUI (desktop_ui/project/onboarding/catalog toolsets, session-gated): annotate_preview, close_terminal, desktop_preview (preview_tool), drive_preview, focus_pane, read_terminal, read_window_below, react_to_message, gui_tour, show_tip, set_theme, desktop_project (project_tools), setup_beat (onboarding), manage_catalog (connectors/tool catalog).
- Connections: manage_connections connectors/tool.py:149 (portal-gated) + dynamic connectors__<connector>__<tool> names dispatched remotely, never registry-resident.
- Notable non-registry: message_agent (injected inline only), setup_mcp shim (inline), context-engine/memory-provider tools (agent-served by name), tool_search/tool_describe/tool_call bridge (synthesized in deferral assembly), x_search/video_analyze etc. gated by check_fns/toolsets (x_search toolset exists in TOOLSETS; tool registered by plugin/provider module outside _TOOL_MODULES core list — verify in provider slice).
Toolsets summary: category toolsets (web, file, terminal, browser*, vision, video, image_gen, video_gen, tts, skills, todo, memory, session_search, clarify, code_execution, delegation, cronjob, kanban, computer_use, connections, discord[_admin], x_search, search-subset), scenario (debugging=terminal+web+file, safe=web+vision+image_gen, coding posture), platform bundles hermes-cli/cron/telegram/discord(+extras)/whatsapp/slack/signal/bluebubbles/email/mattermost/matrix/sms/webhook-safe/api-server/acp/gateway-union.

## 13. Test owners per behavior
- Registry register/dispatch/args-kwargs narrowing/schema validation/cross-toolset atomicity/definitions format/unknown tool/error bounding/check_fn exception+cache/thread-safety/deregister authorization/discovery skip: tests/tools/test_registry.py; probe timeout: test_check_fn_probe_timeout.py; error text: test_registry_store_error_text.py.
- Toolsets get/merge/alias/cycle/resolve memo/include_registry consistency/plugin toolsets: tests/tools/test_toolsets.py; distributions: test_toolset_distributions.py; platform/delegate composites: test_delegate_composite_toolsets.py.
- Definitions memo isolation/copy/eviction/concurrency: tests/test_get_tool_definitions_cache_isolation.py.
- Arg validation missing/unknown via real dispatch: tests/tools/test_arg_validation.py; union coercion: test_arg_coercion_union.py; sanitizer shapes/const unions/llama limits: test_schema_sanitizer.py (+ test_schema_boolean_required.py).
- Bridge hook scope/middleware on underlying tool: tests/tools/test_tool_call_bridge_hook_scope.py; deferral parallel/stub/search fixes: test_deferral_fixes.py; bare-name deferred: tests/agent/test_deferred_tool_bare_name.py; plugin fork tool_search: tests/agent/test_plugin_session_fork_tool_search.py.
- Executor batches/segmented/malformed args: tests/agent/test_local_tool_batches.py, test_malformed_tool_arguments.py, test_malformed_tool_args_no_fallback.py, test_close_interrupted_tool_sequence.py, test_dict_tool_call_args.py; inline memory args: test_inline_tool_executors_memory_args.py.
- Approval parity/plugin hooks/provenance/sensitive writes/clean slate: tests/tools/test_approval_*.py, test_approved_command_clean_slate.py, test_cli_approval_exec_ask_leak.py, tests/approval/*.
- Results budget/spillover: tests/tools/test_budget_config.py, test_sanitize_tool_error.py, tests/agent/test_multimodal_tool_result_spill.py.
- MCP registration/parked revival/multiplex: tests/tools/mcp/test_mcp_parked_tool_revival.py, test_mcp_multiplex_and_isolation.py, test_mcp_pure_contracts.py, test_mcp_adopter_parked_revival.py; connectors MCP: tests/tools/test_connectors_mcp*.py.
- Per-tool owners: tests/tools/test_<tool>.py per module (610 files in tests/tools/, e.g. test_terminal*, test_file*, test_browser_*, test_code_execution*, test_vision*, test_kanban*, test_skills*).

## 14. Rust migration notes
Ports conceptually 1:1: ToolEntry/registry maps (HashMap<String,Arc<ToolEntry>> + RwLock, generation AtomicU64), scoped overlays (profile key), check_fn probes (async tasks with timeout + TTL cache; tokio::time, DashMap memo), toolset resolution (pure functions over static tables — const arrays), get_tool_definitions pipeline (select->filter->rewrite->sanitize->defer->hosted-filter), sanitizer/coercion/validation (pure JSON transformations on serde_json::Value), bridge catalog (BM25 hand-roll or tantivy-lite ranking over in-memory docs), dispatch pipeline (tower-style middleware layers: hosted->scope->pre-hook->guardrail->execute->post/transform), approval gate (state machine + channels for human prompt; floors as pure predicates).
Crate families: serde/serde_json + schemars (schema types) but keep raw Value for MCP passthrough; jsonschema crate (replaces python jsonschema in deferral validation; mind draft differences); tokio (async runtime replaces run_async/thread pools; handlers as async_trait/BoxFuture, sync handlers via spawn_blocking); rg/glob via grep crates for search_files backend; reqwest for web/MCP HTTP; rmcp (official Rust MCP SDK) for MCP client/registration replacing hand-rolled handlers.py lifecycle; tracing for hooks/observability; thiserror/anyhow at boundaries with tool_error JSON mapping.
Risks: (1) Python-specific seams do not port literally — handler __globals__ ownership, caller-frame plugin attribution, inspect.signature kwargs narrowing, ContextVar/thread-local callback propagation, dynamic_schema_overrides closures, lambda arg-mapping handlers: replace with explicit typed ToolContext struct + inventory/link-time registration (inventory crate or generated static table) and accept breaking plugin ABI. (2) schemas.py import side-effect discovery ordering/dup-overwrite semantics must be frozen into a generated manifest or behavior drifts (check_tool_discovery analog = compile-time inventory). (3) check_fn grace/TTL/verdict-window expiry interplay with defs memo is subtle stateful logic — port as single cache struct with tests, not ad-hoc HashMaps. (4) Async bridging (sync handlers, approval waits excluded from deadlines, start-order/authorization gates, abandoned-worker semantics) is the hardest concurrency chunk; tokio cancellation differs from daemon-thread abandonment — wedged sync handler in spawn_blocking cannot be killed, matching Python but must be explicit. (5) Provider schema quirks (sanitizer rename map must round-trip through coercion unrename with $ref resolution) — keep the rename reversible registry-side. (6) Tool-result spillover/archive path translation for remote sandboxes + multimodal envelopes are wire contracts with persistence/compaction slices; migrate together. (7) Hot-path memo copies (defs cache shallow-copy semantics) — use Arc<Vec<...>> carefully so caller mutation cannot poison cache (the #17335 bug class).
