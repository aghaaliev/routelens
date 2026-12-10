# RouteLens roadmap

Milestone 1 is Phase 0. Each subsequent milestone builds on the preceding milestone. Protocol and deadline behavior follows the [architecture specification](SPEC.md).

Each milestone passes when its listed test command and the three repository checks below exit successfully. Use an injected monotonic clock and controlled async producers for timeout and streaming tests. Mock external LLM providers and judges with `respx` inside `gateway/tests/`. Integration fixtures use isolated database schemas, Redis stream and consumer group names, and Qdrant collections, with cleanup after the run.

```bash
uv run ruff check .
uv run mypy gateway/app
uv run pytest -v
```

## 1. Architecture, contracts, and scaffolding

**Complete.** The gateway package includes the executable [Pydantic v2 contracts](../gateway/app/contracts.py).

- A clean Python 3.12 environment installs the gateway and its development dependencies with `uv sync --locked`.
- With Docker Compose 2.24 or later, `POSTGRES_PASSWORD=local-check docker compose --env-file .env.example config --services` succeeds and lists `postgres`, `redis`, `qdrant`, and `gateway`. The password in this command is only used to render the configuration.
- The gateway imports and `GET /healthz` returns HTTP 200 with `{"status":"ok"}` through ASGI without service credentials or running backing services.
- The specification defines the Pydantic v2 request, response, event, and internal records, along with breaker transitions and timeout budgets.

```bash
uv run pytest -v gateway/tests/test_scaffold.py
```

## 2. OpenAI-compatible gateway and request telemetry

**Complete.**

- A valid single-choice text request returns a normalized `chat.completion` document from a configured upstream. Function calls and tool results round-trip with their IDs. Invalid roles, unsupported request fields, and invalid tool references return the specified OpenAI error object before any upstream call.
- Streaming starts with the assistant-role chunk. A gated provider fixture proves the first SSE event reaches the client while later provider output is still blocked. Subsequent deltas preserve text and tool-call order, the finish event has an empty delta, and the optional usage-only event has `choices: []` before one `[DONE]` terminator. A post-commit error emits the specified SSE error and closes the stream without a success terminator. Client disconnect cancels the upstream iterator.
- Each admitted request records `request_id`, `cache_hit`, `router_score`, `selected_tier`, `provider`, `model`, `ttft_ms`, `total_latency_ms`, `prompt_tokens`, `completion_tokens`, `estimated_cost_usd`, and `fallback_triggered`. Cover successful JSON, completed streams, failures, and cancellation. Filling the telemetry handoff returns HTTP 503 with `gateway_overloaded` before any upstream call. With test rates of USD 1.25 and USD 5.00 per million input and output tokens, 8 input and 4 output tokens produce exactly USD 0.000030.

```bash
uv run pytest -v gateway/tests/test_chat_contract.py gateway/tests/test_chat_sse.py gateway/tests/test_request_telemetry.py
```

## 3. ONNX complexity routing and provider resilience

**Complete.**

- Load a versioned ONNX artifact and verify inference against a fixed input corpus. Exercise scores immediately below, at, and above `0.33` and `0.67`. The boundary scores map to Tier 2 and Tier 3 respectively. A timeout at the 20 ms routing budget or an unavailable model yields a Tier 3 decision with score `1.0` and an explicit fallback reason.
- For one provider, three consecutive qualifying failures open the circuit. Before 30 seconds elapse, no call reaches the open provider. At the 30-second boundary, concurrent requests admit exactly one half-open probe. Probe success closes the circuit and resets the count. A qualifying probe failure restarts the cooldown. Failures and successes from another provider leave this circuit unchanged.
- A retryable failure before response commitment admits at most one fallback to a distinct provider within the remaining deadline. Test the connect, non-stream response, first chunk, stream idle, and total budgets against a fake clock. Exercise a 12-second non-stream attempt timeout that leaves time for fallback, and an exhausted absolute deadline that prevents fallback. Once the client stream is committed, the fallback provider receives zero calls. Telemetry identifies the provider and model that served the response and marks fallback when that provider is admitted, including when the primary is skipped.

```bash
uv run pytest -v gateway/tests/test_complexity_router.py gateway/tests/test_provider_circuit_breaker.py gateway/tests/test_provider_fallback.py
```

## 4. Semantic caching and entity and number guard

**Complete.**

- Eligible deterministic, non-streaming text requests can hit the exact cache or reuse a Qdrant candidate whose ONNX embedding meets the cosine similarity threshold. Assert the candidate order and inclusive similarity boundary against a controlled vector fixture. On a verified hit the provider call count is zero, and the current request records zero upstream tokens and cost.
- Prompts with different entities or numbers, or a candidate from a different tenant, policy, or transform, bypass the candidate even at the highest similarity. Streams, tool calls, and ineligible requests bypass cache lookup and insertion. An incomplete or failed provider response creates no cache entry.
- A cache lookup or guard exceeding the shared 75 ms cache budget, or a Redis or Qdrant error, returns a miss and continues to the provider. The recorded `CacheResult` agrees with the response path for a hit, a guard rejection, and a miss without a candidate.

```bash
uv run pytest -v gateway/tests/test_cache_eligibility.py gateway/tests/test_semantic_cache.py gateway/tests/test_cache_guard.py
```

## 5. Asynchronous shadow evaluation

**Complete.** The swap flag identifies which answer appeared first in the initial presentation. Each stored score averages the two judgments for that model, with half points rounded up.

- A sampled, eligible response served by an upstream provider schedules work through Redis Streams. A gated enqueue, shadow provider, and judge fixture proves those operations do not delay the client response. Sampling at 0% enqueues no jobs. Sampling at 100% enqueues one eligible job per completed request. Enqueue failure or expiry leaves the served result unchanged.
- Give the judge the same answers in both presentation orders. Judge inputs identify the answers by position. The `ShadowEvalRecord` stores each integer score against its original model role, marks `swapped_order` correctly, derives `primary`, `shadow`, or `tie` from the scores, and stores the signed Decimal difference between shadow and primary cost.
- The Redis Streams worker acknowledges a message after durable persistence. Redelivery after a simulated crash between persistence and acknowledgment leaves one evaluation per request. A job interrupted or expired before persistence leaves no completed evaluation record.

```bash
uv run pytest -v gateway/tests/test_shadow_enqueue.py gateway/tests/test_pairwise_judge.py gateway/tests/test_shadow_worker.py
```

## 6. Pareto analytics API and dashboard

**Complete.**

- `GET /v1/analytics/pareto` reads persisted telemetry and matched shadow records for the authenticated tenant and filters on `completed_at` in the requested UTC half-open interval `[start, end)`. For each served model, verify nearest-rank p95 total latency over successfully completed requests, mean estimated USD cost over their priced subset, and mean primary score over their judged subset. Return the completed, priced, and judged counts. An empty priced or judged subset yields null for its mean and excludes the model from the frontier.
- A model is dominated when another with all three measurements is no worse on cost, quality, and latency and is strictly better on at least one. Seed known dominated and non-dominated models, identical points, a model without judgments, a model without pricing, a second tenant, and interval-boundary rows. Assert frontier membership, counts, and stable ordering.
- A browser-driven pytest test seeds the same records and loads the dashboard against the real analytics API. Changing the date range refreshes the model counts and frontier. Verify that a range with no records shows an empty state and that the displayed cost, quality, and latency match the API response.

```bash
uv run pytest -v gateway/tests/test_analytics_query.py gateway/tests/test_pareto_frontier.py gateway/tests/test_analytics_dashboard.py
```
