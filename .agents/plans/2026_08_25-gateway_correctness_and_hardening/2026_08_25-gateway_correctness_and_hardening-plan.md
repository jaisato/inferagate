---
name: "2026_08_25-gateway_correctness_and_hardening"
description: "Fix verified correctness bugs in budgets, circuit breaker, billing and streaming; close critical test coverage gaps (semantic cache, cache degradation); harden specs and tooling with mypy in CI and Alembic migrations."
created_at: "2026-08-25T10:33:55Z"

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

last_implementation_at: "2026-08-25T12:15:53Z"
has_completed_all_phases: "true"
---

# Gateway correctness and hardening

## Goal

Fix the verified correctness bugs found in the project-wide analysis (budget enforcement, circuit breaker state machine, billing accuracy, streaming failure signaling), close the critical test coverage gaps (semantic cache has zero tests), and harden the project's specs and tooling (mypy in CI, Alembic migrations, complete `.env.example`).

## Context

InferaGate is an OpenAI-compatible LLM gateway (FastAPI + httpx passthrough) with declarative routing and circuit breakers, dual-layer caching (exact Redis + semantic Qdrant), per-key EUR budgets, PII/injection guardrails and Prometheus telemetry. Architecture decisions live in `docs/adr/` (0001 own core vs LiteLLM, 0002 httpx passthrough, 0003 semantic cache threshold 0.95 + strict param equality). There is no AGENTS.md; conventions are: Spanish docstrings/log messages, ruff (E, F, W, I, UP, B, SIM; line length 100), pytest with `asyncio_mode = "auto"` and respx-mocked backends (79 tests, all passing).

Verification command: `ruff check src tests scripts benchmarks && pytest -v` (same as CI; also available as `make lint` and `make test`).

Key files:

- [src/inferagate/auth/middleware.py](../../../src/inferagate/auth/middleware.py): Bearer auth + budget enforcement. `_verificar()` (L111-129) has a TOCTOU race: concurrent requests all read the same monthly spend before any usage is recorded, so the hard 100% cut can be exceeded.
- [src/inferagate/config.py](../../../src/inferagate/config.py): `PricesConfig.default` (L74-78) defaults to 0.0 EUR, so an empty/missing `prices.yaml` or an unlisted model bills at zero and budget enforcement never triggers.
- [src/inferagate/routing/breaker.py](../../../src/inferagate/routing/breaker.py): `record_success()` (L68-75) unconditionally sets CLOSED. A slow request that started before the breaker opened can close it on completion, bypassing the HALF_OPEN probe protocol.
- [src/inferagate/api/openai_compat.py](../../../src/inferagate/api/openai_compat.py): streaming token estimation (L441-446) counts PII-masked messages (undercounts); a backend dying mid-stream leaves the client with a truncated stream and no error signal (L384-469); token estimation is `len(text) // 4` (L50, TODO for a real tokenizer).
- [src/inferagate/cache/semantic.py](../../../src/inferagate/cache/semantic.py): write failures are logged but not surfaced in metrics (L114-136); the module has zero tests.
- [src/inferagate/cache/exact.py](../../../src/inferagate/cache/exact.py): fail-open degradation paths (Redis down, JSON decode errors) are untested.
- [src/inferagate/db.py](../../../src/inferagate/db.py): schema is created with `Base.metadata.create_all()` (L84-86); no migrations framework.
- [tests/](../../../tests): 79 tests in 10 files; missing suites are named per phase below.

Note: the working directory is not yet a git repository, so committing phases requires `git init` first.

## Phases

### Phase 1: Reliable budget enforcement

Make the per-key monthly budget hard cut trustworthy: detect zero-cost pricing misconfiguration at startup and close the TOCTOU window between the budget check and usage recording.

Public contracts:

- `load_prices_config()` in `src/inferagate/config.py`: emits a startup WARNING when the effective default price is 0.0 EUR and when `prices.yaml` is missing or empty (behavior change, same signature).
- `AuthMiddleware._verificar()` in `src/inferagate/auth/middleware.py`: budget check serialized per key (in-process `asyncio.Lock` per `key_id`) with a pending-spend reservation added to the recorded monthly spend, released when the request's usage row is written.
- New test suite `tests/test_budget_enforcement.py` with cases: `test_budget_exactly_100_percent_returns_429`, `test_budget_99_percent_allows_request`, `test_budget_warning_at_exactly_80_percent`, `test_budget_check_respects_month_boundary`, `test_concurrent_requests_do_not_exceed_budget`, `test_zero_price_default_warns_at_startup`.

To-do:

- [x] Add startup validation in `load_prices_config()`: WARN when `prices.yaml` is missing/empty or the default price is 0.0 EUR (local models listed explicitly at 0.0 stay silent).
- [x] Implement per-key budget serialization in `AuthMiddleware`: an `asyncio.Lock` per `key_id` plus an in-memory pending-spend reservation counted alongside `monthly_spend_eur()` during the check; release/adjust the reservation when usage is recorded.
- [x] Create `tests/test_budget_enforcement.py` with the six cases listed in the public contracts.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 2: Correct circuit breaker state machine

Prevent stale request completions from closing an OPEN breaker so the HALF_OPEN probe protocol is always honored.

Public contracts:

- `CircuitBreaker.record_success()` in `src/inferagate/routing/breaker.py`: closes the breaker only from CLOSED or from a HALF_OPEN probe; a success arriving while OPEN leaves the breaker OPEN (cooldown drives the transition to HALF_OPEN as today). Signature unchanged.
- New test suite `tests/test_breaker_concurrency.py` with cases: `test_late_success_while_open_does_not_close_breaker`, `test_half_open_allows_single_probe_only`, `test_probe_success_closes_breaker`, `test_probe_failure_reopens_breaker`, `test_breaker_metrics_updated_on_state_change`.

To-do:

- [x] Fix `record_success()` so the OPEN state is preserved when a non-probe success arrives; keep closing from HALF_OPEN (probe) and CLOSED.
- [x] Reset `_probe_in_flight` consistently in the new logic and keep the Prometheus gauge (`_publicar()`) in sync.
- [x] Create `tests/test_breaker_concurrency.py` with the five cases listed in the public contracts, using the injectable fake clock.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 3: Honest billing and streaming

Bill from what the client actually sent, with a real tokenizer, and never leave a streaming client without an error signal.

Public contracts:

- Token estimation in `src/inferagate/api/openai_compat.py`: a new `estimate_tokens(text: str, model: str) -> int` helper backed by `tiktoken` (lazy import, fallback to the current `len(text) // 4` heuristic for unknown models or when tiktoken is unavailable), applied to the original pre-guardrail messages captured before PII masking.
- `_reenviar_stream()` in `src/inferagate/api/openai_compat.py`: on a mid-stream backend failure, emits a final SSE error chunk (OpenAI-style `{"error": {...}}` payload) followed by `[DONE]` before closing, instead of truncating silently.
- `pyproject.toml`: `tiktoken` added as an optional dependency (new `tokens` extra or part of `dev`), keeping the core install lean.
- New test suite `tests/test_streaming_edge_cases.py` with cases: `test_streaming_backend_drop_mid_stream_emits_error_and_done`, `test_streaming_usage_missing_estimates_from_original_messages`, `test_estimation_uses_pre_guardrail_messages`, `test_tiktoken_estimation_when_available`, `test_estimation_fallback_without_tiktoken`.

To-do:

- [x] Capture the original messages before guardrails run and use them for token estimation when the backend omits `usage`.
- [x] Implement `estimate_tokens()` with lazy `tiktoken` import and heuristic fallback; replace the `len // 4` call sites; add the optional dependency in `pyproject.toml`.
- [x] Emit an SSE error chunk plus `[DONE]` when the backend stream breaks mid-response, and record the failure in metrics as today.
- [x] Create `tests/test_streaming_edge_cases.py` with the five cases listed in the public contracts.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 4: Semantic cache tested and cache degradation observable

Give the semantic cache its first test suite, surface its silent failures in metrics, and pin down the exact cache's fail-open behavior with tests.

Public contracts:

- `SemanticCache.store()` and `SemanticCache.lookup()` in `src/inferagate/cache/semantic.py`: failures increment the `CACHE_EVENTS` Prometheus counter with a new `error` event label (alongside the existing hit/miss labels). Signatures unchanged.
- New test suite `tests/test_semantic_cache.py` with cases: `test_disabled_if_fastembed_missing`, `test_disabled_if_qdrant_unreachable`, `test_lookup_returns_none_on_qdrant_error`, `test_hit_at_threshold`, `test_miss_below_threshold`, `test_params_mismatch_returns_none`, `test_store_and_retrieve_entry`, `test_store_failure_increments_error_metric` (fastembed/qdrant faked with test doubles; no optional deps required).
- New test suite `tests/test_cache_failures.py` with cases: `test_exact_cache_miss_on_redis_timeout`, `test_exact_cache_miss_on_redis_connection_error`, `test_exact_cache_set_silent_failure_on_redis_down`, `test_exact_cache_miss_on_json_decode_error`, `test_gateway_continues_when_cache_fails`.

To-do:

- [x] Add the `error` event to `CACHE_EVENTS` metric recording in the semantic cache's lookup/store exception handlers.
- [x] Create `tests/test_semantic_cache.py` with fakes for the embedder and the Qdrant client, covering the eight cases listed in the public contracts.
- [x] Create `tests/test_cache_failures.py` covering the exact cache degradation paths with a failing DummyRedis variant.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

### Phase 5: Spec and tooling hardening

Close the spec-level gaps: complete the documented configuration surface, enforce the existing type hints in CI, and version the database schema.

Public contracts:

- `.env.example`: adds `IG_SEMANTIC_EMBEDDING_MODEL` and `IG_SEMANTIC_COLLECTION` with inline comments and their defaults.
- CI (`.github/workflows/ci.yml`) and `pyproject.toml`: a `mypy src` step with a `[tool.mypy]` config (pragmatic strictness; third-party stubs ignored where missing); `mypy` added to the `dev` extra; `make typecheck` target in the Makefile.
- Alembic: `alembic/` directory with `env.py` wired to `IG_DATABASE_URL` and an initial migration matching the current `api_keys` and `usage` tables; `alembic` added to project dependencies; `init_db()` in `src/inferagate/db.py` documented as dev/test-only, with the migration workflow documented in the README.

To-do:

- [x] Add the two missing semantic cache variables to `.env.example` with comments.
- [x] Configure mypy in `pyproject.toml`, add it to the `dev` extra, add a `make typecheck` target and a CI step, and fix the type errors it surfaces.
- [x] Introduce Alembic: config, `env.py` reading `IG_DATABASE_URL`, initial autogenerated migration matching the current schema, and README section on running migrations; keep `init_db()` for tests.
- [x] Verify the changes in terms of typechecking, linting and tests using the project's verification command (`ruff check src tests scripts benchmarks && mypy src && pytest -v`). Fix issues if any.
- [x] STOP. Present the changes to the user for review and suggest commit messages. Do NOT proceed to the next phase until the user explicitly asks.

## Next step

All phases complete. Review the Phase 5 changes and commit them to close the plan.

Typed, migrated and battle-tested, the gateway rests: 🏁 👁️ 🧮 ⚡ 💶 🔒 < 🐢 💨 (Turbotuga™, [Codely](https://codely.com)'s mascot).
