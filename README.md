# RouteLens

RouteLens is an OpenAI-compatible gateway that routes routine requests to fast mini models and gives harder requests access to heavy reasoning models. A middle tier covers prompts that need more capability at a lower cost than the heaviest model. The Pareto dashboard shows the cost, judged quality, and p95 latency of each served model so teams can see what they gain by moving up a tier.

Send requests to `POST /v1/chat/completions` with the model alias `routelens-auto`. The response identifies the concrete model that served the request.

## Quickstart

Install [uv](https://docs.astral.sh/uv/) and Docker with Compose 2.24 or later. From the repository root, copy `.env.example` to `.env` and set `POSTGRES_PASSWORD` and `ROUTELENS_GATEWAY_API_KEY` to local values you choose. The demo uses synthetic request telemetry and pairwise scores, so it needs no provider API keys.

```bash
docker compose up --build -d --wait
uv run scripts/seed_demo.py
```

Open [the dashboard](http://localhost:8008/dashboard), enter your gateway API key, and click **Refresh**. The default range shows seven UTC calendar dates. Click a plot marker to inspect its cost, quality, and p95 latency. The seed command can be rerun to refresh the same demo records for the current dates. With multiple gateway tenants configured, select a tenant using `uv run scripts/seed_demo.py --tenant <tenant-id>` and enter that tenant's key.

The demo shows 1,800 completions and 360 paired judgments across four models. Green diamonds mark the three Pareto-optimal tiers. The gray point marks `legacy-general-v1`, which costs more per request, has higher p95 latency, and scores lower on judged quality than `tier-2-balanced`. Across the four models, the estimated provider cost is $3.00, 39.4% below the $4.95 estimate for the same synthetic tokens at Tier 3 rates.

![RouteLens dashboard in Chromium showing three green Pareto-optimal diamonds and the gray dominated legacy model](docs/assets/dashboard-preview.png)

## Architecture

```mermaid
flowchart TB
    subgraph Hot["Hot path · POST /v1/chat/completions"]
        direction LR
        Cache["Exact and semantic cache<br/>Redis + Qdrant"]
        Router["ONNX router"]
        Breaker["Circuit breaker<br/>Same-tier fallback"]
        Tee["SSE tee"]
        Response["Client response"]
        Cache -->|Miss or bypass| Router --> Breaker -->|Stream| Tee --> Response
        Cache -->|Hit| Response
        Breaker -->|JSON| Response
    end

    subgraph Cold["Cold path"]
        direction LR
        Streams["Redis Streams"]
        Worker["Shadow worker"]
        Judge["Pairwise judge"]
        DB[("PostgreSQL<br/>Telemetry + evaluations")]
        Dashboard["Pareto dashboard"]
        Streams --> Worker --> Judge --> DB --> Dashboard
    end

    Hot -.->|Async handoff| Cold
```

The request writer persists telemetry directly to PostgreSQL. Sampled completions enter Redis Streams for shadow evaluation.

## Verified engineering guarantees

| Area | Behavior exercised by the test suite |
| --- | --- |
| Streaming | Sends the first normalized SSE frame while the upstream is still producing output, preserves tool-call order, and cancels the upstream on disconnect. Post-commit failures end the stream without a success marker. |
| Routing and resilience | Enforces the router budget and selects Tier 3 on degradation. A per-provider breaker grants one half-open probe per worker and permits at most one same-tier fallback before response commitment and within the original deadline. |
| Cache isolation | Scopes reuse by tenant and serving policy, checks protected entities and numbers, and records zero provider tokens and cost on a hit. Cache timeouts proceed to routing. |
| Telemetry and evaluation | Reserves bounded telemetry capacity at admission. Persists request records asynchronously and drains on graceful shutdown. Runs sampled shadow completions and judging off the response path, and acknowledges jobs after idempotent persistence. |
| Tenant-scoped analytics | Joins telemetry and judged pairs in PostgreSQL for the authenticated tenant and UTC interval. The frontier minimizes mean cost and nearest-rank p95 latency and maximizes mean judged quality. |

## Connect live providers

- Configure `ROUTELENS_PRIMARY_BASE_URL` (including the version path), `ROUTELENS_PRIMARY_API_KEY`, and `ROUTELENS_PRIMARY_TIER_3_MODEL`. Set the corresponding Tier 1 and Tier 2 model names to route across distinct models. Unset model names inherit Tier 3. To use a distinct fallback provider, configure the corresponding `ROUTELENS_FALLBACK_*` settings.
- The gateway ships with a trained ONNX complexity router. To override it, set `ROUTELENS_ROUTER_MODEL_PATH` to a compatible artifact. Redis supports exact caching. Semantic reuse also needs Qdrant and an ONNX embedding artifact at `ROUTELENS_EMBEDDING_MODEL_PATH`. Mount custom artifacts in the gateway container when using Compose. [ONNX tensor interfaces](docs/SPEC.md#routing-caching-and-shadow-evaluation)
- Set `ROUTELENS_PRICING_FILE` to a mounted JSON pricing table keyed by provider and concrete model. Rates are USD per million tokens. The gateway stores the rate revision with each request.

  ```json
  {
    "revision": "example-v1",
    "providers": {
      "primary": {
        "your-model": {
          "prompt_usd_per_million": "1.25",
          "completion_usd_per_million": "5.00"
        }
      }
    }
  }
  ```

- Set `ROUTELENS_SHADOW_ENABLED=true` and configure the shadow and judge targets to collect live pairwise evaluations. The sample rate defaults to 1%. The database role needs permission to create and upgrade the telemetry and evaluation tables on first use.
- Clients authenticate with `Authorization: Bearer <gateway-key>`. Use either `ROUTELENS_GATEWAY_API_KEY` for the default tenant or `ROUTELENS_GATEWAY_API_KEYS` for a JSON map of tenant IDs to unique keys. `GET /healthz` checks process liveness.

## Verify and benchmark

```bash
uv run ruff check .
uv run mypy gateway/app
uv run pytest -v
```

For the PostgreSQL and Redis integration tests, set `ROUTELENS_TEST_POSTGRES_URL` to a disposable `postgresql+asyncpg://` database URL whose role can create and drop schemas, and set `ROUTELENS_TEST_REDIS_URL` to a test Redis URL. Install Chromium with `uv run playwright install chromium` or set `ROUTELENS_TEST_CHROMIUM_EXECUTABLE` to an installed Chromium binary.

### Reproduce router training

The classifier uses word and character n-grams and structural features from the latest user prompt. The dataset contains 621 labeled English prompts, with 405 for training, 108 for validation, and 108 for testing. Each split has equal tier counts, and all prompts from a scenario stay in one split. Training fits the vocabulary and weights, validation selects regularization, and the held-out test scores the exported model through the gateway's ONNX Runtime router.

Once the locked dependencies are installed or cached, training and evaluation run offline from the repository root.

```bash
uv run --offline --locked python -m ml_router.train
```

The command writes the ONNX model and vocabulary metadata to `ml_router/artifacts/` and saves the accuracy, macro-F1, per-tier metrics, and confusion matrix in [`ml_router/eval_metrics.json`](ml_router/eval_metrics.json).

### Measure local overhead

With Redis and Qdrant running, measure local router, cache, and streaming latency using the mocked upstream.

```bash
uv run --locked benchmarks/run_overhead_bench.py
```

| Router | Held-out accuracy | Macro-F1 | CPU p50 (ms) | CPU p95 (ms) | CPU p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trained ONNX complexity classifier | 83.33% (90/108) | 0.833326 | 0.183 | 0.274 | 0.384 |

Router latency includes feature extraction, worker dispatch, inference, and the tier decision. The CPU run used 1,000 measured iterations after 100 warm-ups. [Measurement setup and full results](docs/BENCHMARK_REPORT.md)

| Documentation | Contents |
| --- | --- |
| [Specification](docs/SPEC.md) | API contracts, ONNX interfaces, timeout budgets, and telemetry semantics |
| [Roadmap](docs/ROADMAP.md) | Six completed milestones and their acceptance tests |
| [Benchmark report](docs/BENCHMARK_REPORT.md) | Held-out router metrics, reproduction commands, and local p50/p95/p99 timings |
