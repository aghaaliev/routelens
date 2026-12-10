# smartllmgateway

RouteLens serves OpenAI-compatible `POST /v1/chat/completions` requests using
the public model `routelens-auto`. Set `stream: true` for server-sent events.

Copy `.env.example` to `.env` to configure the service.

- Set either `ROUTELENS_GATEWAY_API_KEY` for tenant `default` or
  `ROUTELENS_GATEWAY_API_KEYS` to a JSON object mapping tenants to unique keys.
  Clients send the key in `Authorization: Bearer <gateway-key>`.
- Set `ROUTELENS_PRIMARY_BASE_URL` to the upstream API root, including its
  version path, and configure `ROUTELENS_PRIMARY_API_KEY` and
  `ROUTELENS_PRIMARY_TIER_3_MODEL` for the concrete model to serve.
- Set `POSTGRES_PASSWORD` and the Postgres connection settings. The background
  writer creates the `request_telemetry` table on the first write. The database
  role needs permission to create the table or insert into an existing table.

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
