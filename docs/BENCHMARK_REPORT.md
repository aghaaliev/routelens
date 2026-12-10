# RouteLens local overhead benchmark

Measured on 2026-12-10T04:37:25+00:00 using Linux 6.18.64 (x86_64),
AMD EPYC 9V74 80-Core Processor, Python 3.12.14, ONNX Runtime 1.32.0,
Redis 7.4.12, and Qdrant 1.15.5.

## Results

Each latency row uses 1,000 samples after 100 warm-up iterations.
The benchmark runs one request at a time, measures wall time with
`perf_counter_ns`, and uses nearest-rank percentiles. Model loading, cache seeding,
and setup are outside the measured intervals.

| Router | Test prompts | Accuracy | Macro-F1 | CPU p50 (ms) | CPU p95 (ms) | CPU p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trained ONNX complexity classifier | 108 | 0.833333 | 0.833326 | 0.183 | 0.274 | 0.384 |

The held-out evaluation and latency measurements use the checked-in router artifact with
SHA-256 `0c68f5dd43ad994bff44da744b1fff2804f86426b16894b76583fa3e0c2eaadb`. [Per-tier metrics and confusion matrix](../ml_router/eval_metrics.json)

| Operation | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: |
| Semantic cache hit | 3.526 | 4.706 | 6.585 |
| Semantic cache miss (guard rejection) | 3.091 | 4.081 | 5.531 |
| SSE first-content forwarding | 0.037 | 0.065 | 0.090 |
| SSE full forwarding | 0.465 | 0.555 | 0.714 |
| Local SSE request to `[DONE]` | 1.515 | 1.833 | 2.241 |

## Reproduce

Set up the Compose `.env` as described in the [quickstart](../README.md#quickstart), then run from the repository root.

```bash
docker compose up -d --wait redis qdrant
uv run --locked benchmarks/run_overhead_bench.py --samples 1000 --warmup 100 --report docs/BENCHMARK_REPORT.md
```

Use `--redis-url` and `--qdrant-url` for nondefault local ports. The benchmark writes one
temporary cache entry and creates a uniquely named Qdrant collection, then removes both.
The script needs no provider API keys or PostgreSQL connection.

## Measurement boundaries

- **ONNX router inference** times `ComplexityRouter.route` with the CPU execution provider.
  The benchmark cycles through the held-out prompts in dataset order. The measurement includes
  worker dispatch, feature extraction, native inference, and the routing decision.
- **Semantic cache hit and miss** time `CompletionCache.lookup` against live Redis and Qdrant.
  Both requests differ from the indexed prompt and use ONNX embeddings and cosine search.
  The paraphrase passes the guard and reads the Redis payload. Changing `10 words` to `11 words`
  triggers a miss on the same candidate. The benchmark checks the observed similarity and guard
  outcome on every lookup. Cache writes and subsequent provider work are outside these rows.
- **SSE first-content forwarding** measures the interval between the mock transport yielding the
  first content frame and the gateway emitting its corresponding ASGI body message. **SSE full
  forwarding** starts at the upstream role frame and ends at downstream `[DONE]`. Both intervals
  include real parsing, normalization, and SSE serialization. The stream contains an assistant-role
  frame, 8 content frames, a `stop` frame, and `[DONE]`.
- **Local SSE request to `[DONE]`** starts at the in-process HTTPX request and ends at the same
  ASGI boundary. It also covers gateway authentication, validation, real ONNX routing, breaker
  admission, provider request setup, and the latency of the RESPX fixture itself.

The cache benchmark uses a small synthetic ONNX embedding fixture. The upstream SSE body is fixed
and has no artificial delay. The gateway and clients run in-process for the streaming measurements,
with telemetry drained to an in-memory store and shadow evaluation disabled. These timings exclude
provider inference and network latency, downstream socket and client backpressure, and persistent
telemetry. Model size, index size, and concurrent workloads can change the distributions.

## Pareto dashboard demo

The seeded dashboard shows four models. The three serving tiers are Pareto-optimal and
`legacy-general-v1` is Dominated, with higher cost, higher p95 latency, and lower mean judge
quality than `tier-2-balanced`. [Dashboard screenshot](assets/dashboard-preview.png)
