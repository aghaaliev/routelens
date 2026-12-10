# AGENTS.md — Smart LLM Gateway Engineering Contract

## Project Overview
We are building **RouteLens**, an OpenAI-compatible Smart LLM Gateway with:
1. Low-latency Semantic Caching (ONNX embeddings + Qdrant + entity/number guard)
2. Fine-tuned ONNX Complexity Router (Tier 1 / Tier 2 / Tier 3 dynamic routing)
3. Provider Circuit Breaker & Automatic Fallback
4. Non-blocking Async Shadow Mode & Pairwise LLM-as-a-Judge Evaluation
5. Pareto Cost-Quality-Latency Analytics API & Dashboard

## Hard Engineering Rules
- **Python 3.12+**, strict type hints everywhere (`mypy --strict` must pass on `gateway/app`).
- **Async-first Hot Path:** NEVER run blocking I/O, synchronous DB calls, or LLM Judge calls inside the `/v1/chat/completions` request lifecycle. All shadow evals MUST be enqueued to Redis Streams asynchronously.
- **SSE Streaming Fidelity:** Streaming responses (`stream=True`) must yield chunks to the client immediately via an async generator tee without buffering the full response first.
- **Zero Fake Implementations:** Never write placeholder functions, hardcoded mock scores in production code, or `pass` stubs for scoped milestone features. External LLM providers must be mocked ONLY inside `gateway/tests/` using `respx`.
- **Deterministic Pricing & Telemetry:** Every request must record: `request_id`, `cache_hit`, `router_score`, `selected_tier`, `provider`, `model`, `ttft_ms`, `total_latency_ms`, `prompt_tokens`, `completion_tokens`, `estimated_cost_usd`, and `fallback_triggered`.
- **Security:** Never hardcode API keys. Read all secrets from environment variables via `pydantic-settings`.

## Mandatory Verification Commands
Before marking ANY task complete, run and verify all of the following pass with zero errors:
1. `uv run ruff check .`
2. `uv run mypy gateway/app`
3. `uv run pytest -v`
