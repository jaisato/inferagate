---
name: "2026_08_30-guardrails_resilience_and_ops"
description: "Close the multimodal guardrail bypass and PII regex gaps, fix runtime leaks (lock dict, semantic cache permanent disable, breaker probe ambiguity), make the A/B investment and key management operable from the CLI, honor the privacy flag, close remaining test coverage, and decompose the Gateway orchestrator."
created_at: "2026-08-30T08:39:01Z"

created_by:
  tool: "Claude Code"
  model:
    name: "Claude Fable"
    version: "5"
    reasoning_effort: "high"

implemented_by:
  tool: "Claude Code"
  model:
    name: "Claude Fable"
    version: "5"
    reasoning_effort: "high"

last_implementation_at: "2026-09-01T07:55:55Z"
has_completed_all_phases: "true"
---

# Guardrails, resilience and ops

## Goal

Fix the verified business-logic and resilience issues found in the second project-wide analysis (multimodal guardrail bypass, PII regex false negatives, unbounded lock dict, permanently-disabled semantic cache, breaker probe ambiguity), make the platform operable (A/B report, key management CLI, usage index), finish the privacy and billing polish, close the remaining test coverage gaps, and decompose the Gateway orchestrator.

## Context

InferaGate is an OpenAI-compatible LLM gateway (FastAPI + httpx passthrough). The previous plan (`.agents/plans/2026_08_25-gateway_correctness_and_hardening/`) already hardened budgets (PendingSpend ledger + per-key lock), the circuit breaker (stale successes no longer close from OPEN), billing (pre-guardrail messages + optional tiktoken), streaming failure signaling, cache observability, and added mypy to CI plus Alembic migrations. The suite has 108 tests (~93% coverage); verification command: `ruff check src tests scripts benchmarks && mypy src && pytest -v` (also `make lint`, `make typecheck`, `make test`).

Findings this plan addresses, with the evidence:

- [src/inferagate/guardrails/pii.py](../../../src/inferagate/guardrails/pii.py) (L115-121) and [src/inferagate/guardrails/injection.py](../../../src/inferagate/guardrails/injection.py) (L68-71): list-based (multimodal) `content` bypasses BOTH guardrails entirely; only `str` content is processed. Verified with a DNI and an injection phrase inside content lists.
- [src/inferagate/guardrails/pii.py](../../../src/inferagate/guardrails/pii.py) (L25-28): DNI/NIE/IBAN regexes miss double separators and dashed IBANs; IBAN has no mod-97 checksum (DNI/NIE do validate). [injection.py](../../../src/inferagate/guardrails/injection.py) L51: the base64 pattern flags legitimate JWTs/API keys (>=120 alphanumeric chars).
- [src/inferagate/auth/middleware.py](../../../src/inferagate/auth/middleware.py): the per-key `asyncio.Lock` dict is keyed by the hash of ANY presented token, valid or not, and never shrinks: unbounded memory growth under invalid-key floods.
- [src/inferagate/cache/semantic.py](../../../src/inferagate/cache/semantic.py) (L81): any transient Qdrant/init error sets `_enabled = False` forever; only a gateway restart re-enables the cache.
- [src/inferagate/routing/breaker.py](../../../src/inferagate/routing/breaker.py): documented residual case: in HALF_OPEN with the probe in flight, a stale success is indistinguishable from the probe's and closes the breaker; fixable with a probe permit in the API.
- [src/inferagate/routing/ab.py](../../../src/inferagate/routing/ab.py) + [db.py](../../../src/inferagate/db.py): `usage.ab_group` is persisted but nothing reads it; no `(key_id, ts)` index for spend queries.
- [src/inferagate/settings.py](../../../src/inferagate/settings.py) (L61): `IG_LOG_PROMPTS` is defined but never checked anywhere. [telemetry/cost.py](../../../src/inferagate/telemetry/cost.py): EUR cost accumulates as unrounded float.
- scripts/: only `create_key.py` exists; disabling, updating or listing keys requires raw SQL.
- Coverage gaps (from the 93% report): provider error paths ([routing/providers/openai_like.py](../../../src/inferagate/routing/providers/openai_like.py) at 81%: 4xx/5xx/headers), gateway streaming error paths (4xx during setup, 502/503), config loading errors, scripts, and no test runs the Alembic migration.
- [src/inferagate/api/openai_compat.py](../../../src/inferagate/api/openai_compat.py): the Gateway class is ~657 lines with 8 dependencies and repeated breaker/retry/metrics/usage patterns across chat, stream and embeddings.

Confirmed NON-issue: `apply_pii()` does not mutate message dicts in place (creates new dicts), so the pre-guardrail billing capture from the previous plan is correct.

## Phases

### Phase 1: Multimodal-proof guardrails

Close the guardrail bypass for list-based content and the PII regex false negatives; stop flagging legitimate long tokens as injection.

Public contracts:

- `apply_pii()` in `src/inferagate/guardrails/pii.py`: signature unchanged; when `content` is a list, text parts (`{"type": "text", "text": ...}`) are masked/blocked and non-text parts pass through untouched.
- `score_messages()` in `src/inferagate/guardrails/injection.py`: signature unchanged; scores the text extracted from list content too.
- PII regexes: DNI/NIE/IBAN tolerate up to two whitespace/dash separator characters (`12345678 - Z`, `ES91-2100-0418-4502-0005-1332`); new `iban_valido()` mod-97 check so only valid IBANs are masked.
- Injection base64 pattern: tightened (longer minimum, lower weight) so a lone JWT or API key does not score; the tests pin the exact behavior.
- New test suite `tests/test_guardrails_edge_cases.py` with cases: `test_pii_masks_multimodal_text_parts`, `test_pii_block_triggers_on_multimodal_content`, `test_injection_detects_in_multimodal_content`, `test_dni_with_double_separators_masked`, `test_iban_with_dashes_masked`, `test_iban_invalid_checksum_not_masked`, `test_nie_invalid_letter_not_masked`, `test_jwt_alone_not_flagged_as_injection`, `test_non_text_parts_pass_through_unchanged`.

To-do:

- [x] Handle list-based `content` in `apply_pii()` (mask/block text parts, preserve the rest) and in `score_messages()` (score extracted text).
- [x] Harden the DNI/NIE/IBAN regexes for separators and add `iban_valido()` (mod-97) gating the IBAN mask.
- [x] Tune the base64 injection pattern so lone JWTs/API keys stop scoring.
- [x] Create `tests/test_guardrails_edge_cases.py` with the nine cases listed in the public contracts.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && mypy src && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 2: Runtime leaks and resilience

Bound the auth lock dict to real keys and let the semantic cache recover from transient errors.

Public contracts:

- `AuthMiddleware` in `src/inferagate/auth/middleware.py`: the budget lock is keyed by `key_id` and created only AFTER the key is validated; `_verificar()` splits into a lock-free key fetch and a spend computation under the per-key lock. Invalid tokens allocate nothing. External behavior (401/429/warning header) unchanged.
- `SemanticCache._ensure()` in `src/inferagate/cache/semantic.py`: a runtime init failure (Qdrant down) schedules a retry after a cooldown (60 s, monotonic clock) instead of disabling forever; a missing optional dependency still disables permanently.
- `_ENCODERS` in `src/inferagate/api/openai_compat.py`: guarded by a `threading.Lock` (it is populated from threadpool workers).
- New test suite `tests/test_runtime_resilience.py` with cases: `test_invalid_tokens_do_not_grow_lock_dict`, `test_locks_are_keyed_by_key_id`, `test_budget_check_still_serialized_per_key`, `test_semantic_cache_retries_after_cooldown`, `test_semantic_cache_missing_deps_disable_permanently`, `test_encoders_cache_populates_once_under_threads`.

To-do:

- [x] Restructure the middleware: lock-free key lookup, then per-`key_id` lock for the spend check; drop the token-hash lock dict.
- [x] Add the retry-after-cooldown path to `SemanticCache._ensure()` with an injectable clock for tests.
- [x] Guard `_ENCODERS` with a lock.
- [x] Create `tests/test_runtime_resilience.py` with the six cases listed in the public contracts.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && mypy src && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 3: Breaker probe permits

Remove the last half-open ambiguity: only the actual probe can close the breaker.

Public contracts:

- `CircuitBreaker.allow_request()` in `src/inferagate/routing/breaker.py`: returns a truthy `BreakerPermit` (with `is_probe: bool`) instead of a bare bool, or `None` when rejected; `record_success(permit)` and `record_failure(permit)` take the permit, and only a probe permit closes from HALF_OPEN (a stale success with the probe in flight no longer closes). A stale failure during HALF_OPEN no longer reopens; only the probe's failure does.
- Call sites updated in `src/inferagate/api/openai_compat.py` (`_chat_no_stream`, `_chat_stream`, `_reenviar_stream`, `embed`).
- Existing suites `tests/test_breaker.py` and `tests/test_breaker_concurrency.py` adapted; new cases added to `tests/test_breaker_concurrency.py`: `test_stale_success_with_probe_in_flight_does_not_close`, `test_stale_failure_in_half_open_does_not_reopen`, `test_probe_permit_failure_reopens`.

To-do:

- [x] Introduce `BreakerPermit` and migrate `allow_request()`/`record_success()`/`record_failure()` to the permit API.
- [x] Update the four Gateway call sites and any other callers (`graft callers` to be sure).
- [x] Adapt the existing breaker suites and add the three new cases.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && mypy src && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 4: A/B report and usage index

Make the persisted `ab_group` data actionable and speed up spend queries.

Public contracts:

- New helper `ab_summary(session, alias, start, end)` in `src/inferagate/db.py`: returns per-group aggregates (requests, avg/p95 latency_ms, tokens in/out, cost_eur, cached ratio) from the `usage` table.
- New CLI `scripts/ab_report.py`: `python scripts/ab_report.py --alias <alias> [--month YYYY-MM]` printing a markdown comparison table (reads `IG_DATABASE_URL` via `Settings`, same as the gateway).
- New Alembic migration adding index `ix_usage_key_ts` on `usage(key_id, ts)`.
- New test suite `tests/test_ab_report.py` with cases: `test_ab_summary_aggregates_by_group`, `test_ab_summary_ignores_rows_without_group`, `test_ab_report_renders_markdown_table`, `test_migrations_upgrade_head_creates_schema_and_index` (runs `alembic upgrade head` on a temp SQLite and inspects it, closing the no-migration-test gap).

To-do:

- [x] Implement `ab_summary()` in `db.py` and the `scripts/ab_report.py` CLI on top of it.
- [x] Add the Alembic revision creating `ix_usage_key_ts`; keep `alembic check` clean by adding the index to the ORM model too.
- [x] Create `tests/test_ab_report.py` with the four cases listed in the public contracts.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && mypy src && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 5: Key management CLI

Operate keys without raw SQL: list, update, disable.

Public contracts:

- New CLI `scripts/list_keys.py` (`[--show-spend]`): table with id, name, budget, current-month spend, ratio, disabled, created_at.
- New CLI `scripts/update_key.py`: `--key-id N [--budget X] [--pii-mode off|mask|block] [--injection-mode off|log|block] [--disable | --enable]`.
- Shared DB access through `Settings` + `make_session_factory` (same pattern as `create_key.py`); any new query helper lives in `db.py`.
- New test suite `tests/test_key_scripts.py` with cases: `test_list_keys_shows_spend_and_ratio`, `test_update_key_changes_budget_and_modes`, `test_disable_key_via_cli_blocks_requests` (end-to-end through the middleware), `test_create_key_stores_hash_and_modes` (covers the existing script), `test_update_key_unknown_id_fails_cleanly`.

To-do:

- [x] Implement `scripts/list_keys.py` and `scripts/update_key.py` reusing the `create_key.py` conventions.
- [x] Create `tests/test_key_scripts.py` with the five cases listed in the public contracts.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && mypy src && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 6: Privacy, billing precision and remaining coverage

Honor the privacy flag, make EUR costs deterministic, and close the last coverage gaps.

Public contracts:

- `IG_LOG_PROMPTS` honored: the gateway logs prompt content at DEBUG level only when `settings.log_prompts` is true (one helper used from `Gateway.chat()`/`embed()`); with the flag off (default) no code path logs message content.
- `PriceBook.cost_eur()` in `src/inferagate/telemetry/cost.py`: result rounded to 6 decimals (EUR micro-precision); existing cost tests adjusted if needed.
- New test suites:
  - `tests/test_provider_errors.py`: `test_backend_5xx_raises_http_error_with_truncated_body`, `test_backend_4xx_raises_client_error`, `test_headers_without_api_key_env`, `test_headers_with_api_key_set`, `test_embeddings_5xx_raises`, `test_stream_4xx_before_first_chunk_raises_client_error`.
  - `tests/test_streaming_error_paths.py`: `test_stream_4xx_during_setup_returns_json_error`, `test_stream_all_backends_fail_returns_502`, `test_stream_all_breakers_open_returns_503`.
  - `tests/test_config_loading.py`: `test_models_config_missing_file_raises`, `test_models_config_invalid_yaml_raises`, `test_models_config_empty_aliases_rejected`, `test_prices_config_missing_file_raises`, `test_prices_config_malformed_structure_raises`.
  - `tests/test_privacy_and_cost.py`: `test_prompts_not_logged_by_default`, `test_prompts_logged_at_debug_when_enabled`, `test_cost_rounded_to_six_decimals`.

To-do:

- [x] Implement the `log_prompts`-gated DEBUG logging helper and wire it into chat and embeddings.
- [x] Round `cost_eur()` to 6 decimals and adjust affected tests.
- [x] Create the four test suites with the named cases above.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && mypy src && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 7: Gateway decomposition

Split the 657-line orchestrator into focused components with zero behavior change.

Public contracts:

- New modules under `src/inferagate/api/`: `execution.py` (`BackendExecutor`: breaker permit + retry wrapper shared by chat/stream/embed), `usage.py` (`UsageRecorder`: metrics + pending ledger + DB row), `streaming.py` (`StreamRelay`: SSE forwarding, token accounting, error chunk emission).
- `Gateway` in `src/inferagate/api/openai_compat.py` keeps orchestration only (target under ~400 lines); its `__init__` signature and every HTTP contract (endpoints, headers, error payloads) stay byte-identical.
- No new behavior: the full existing suite (all phases included) must pass unchanged; that suite IS the contract.

To-do:

- [x] Extract `BackendExecutor`, `UsageRecorder` and `StreamRelay`, removing the duplicated breaker/retry/metrics/usage patterns across chat, stream and embeddings.
- [x] Keep `Gateway.__init__` and all HTTP contracts unchanged; run `graft callers` on moved symbols to catch stragglers.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && mypy src && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

## Next step

All phases complete. Review the Phase 7 changes and commit them to close the plan.

The map is walked, the gateway stands in order: 🏆 🕯️ 🗝️ 📊 🎫 🧱 🛡️ 🗺️ < 🐢 💨 (Turbotuga™, [Codely](https://codely.com)'s mascot).
