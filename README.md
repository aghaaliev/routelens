# smartllmgateway

RouteLens serves OpenAI-compatible `POST /v1/chat/completions` requests using
the public model `routelens-auto`. Set `stream: true` for server-sent events.

Copy `.env.example` to `.env` to configure the service.

- Set either `ROUTELENS_GATEWAY_API_KEY` for tenant `default` or
  `ROUTELENS_GATEWAY_API_KEYS` to a JSON object mapping tenants to unique keys.
  Clients send the key in `Authorization: Bearer <gateway-key>`.
- Set `ROUTELENS_PRIMARY_BASE_URL` to the upstream API root, including its
  version path, and configure `ROUTELENS_PRIMARY_API_KEY` and
  `ROUTELENS_PRIMARY_TIER_3_MODEL`. Set the corresponding Tier 1 and Tier 2
  model names to serve those tiers with different models. An unset Tier 1 or
  Tier 2 model uses that provider's Tier 3 model.
- Set `ROUTELENS_ROUTER_MODEL_PATH` to a versioned ONNX artifact that follows
  the [router contract](docs/SPEC.md#routing-caching-and-shadow-evaluation).
  The gateway selects Tier 3 if the router is unavailable or exceeds its
  20 ms budget.
- Configure the optional `ROUTELENS_FALLBACK_*` settings for a distinct
  upstream. The gateway can admit one fallback attempt in the selected tier
  before the response is committed, subject to the remaining request deadline.
- Set `ROUTELENS_REDIS_URL` to enable exact response caching. For semantic
  reuse, also set `ROUTELENS_QDRANT_URL` and `ROUTELENS_EMBEDDING_MODEL_PATH`
  with an artifact that follows the [embedding contract](docs/SPEC.md#routing-caching-and-shadow-evaluation).
  Eligible requests use `temperature: 0` and a single non-streaming user turn.
  Use `ROUTELENS_CACHE_POLICY_REVISION` to invalidate entries when serving
  policy changes outside the gateway configuration.
- Set `POSTGRES_PASSWORD` and the Postgres connection settings. The background
  writer creates the `request_telemetry` table on the first write. The database
  role needs permission to insert records and create the table on first use.
  Upgrading an existing table also requires permission to add the routing and
  cache audit columns once.

With Postgres running, start the gateway with `uv run uvicorn gateway.app:app`.
`GET /healthz` reports process liveness.

Set `ROUTELENS_PRICING_FILE` to a JSON file to record estimated costs. Use the
configured concrete model name as the key under `primary`. Rates are USD per
million tokens.

```json
{
  "revision": "2026-01",
  "providers": {
    "primary": {
      "example-model": {
        "prompt_usd_per_million": "1.25",
        "completion_usd_per_million": "5.00"
      }
    }
  }
}
```

## Pareto analytics

Open `/dashboard` on the running gateway, enter your gateway API key, and
select a UTC date range. Each date represents midnight UTC. The start date is
included and the end date is excluded.

`GET /v1/analytics/pareto` accepts the same bearer key as chat completions and
requires `start` and `end` timestamps with explicit UTC offsets. It returns
the UTC interval, a `models` array with per-model metrics and sample counts,
and a `frontier` array of model IDs. Both arrays are ordered by model ID. Cost
means are decimal strings in USD. Missing cost or quality means are `null`.

To run the analytics acceptance tests, set `ROUTELENS_TEST_POSTGRES_URL` to a
`postgresql+asyncpg://` test database URL. The test role needs permission to
create and drop isolated schemas. Install Chromium with
`uv run playwright install chromium` or set `ROUTELENS_TEST_CHROMIUM_EXECUTABLE`
to the path to an installed Chromium executable. Run the three analytics tests
listed in the [roadmap](docs/ROADMAP.md#6-pareto-analytics-api-and-dashboard).
