"""Persist the same analytics dataset for HTTP and browser integration tests."""

import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from time import monotonic
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import create_async_engine

from gateway.app import create_app
from gateway.app.analytics import PostgresAnalyticsStore
from gateway.app.contracts import ShadowEvalRecord
from gateway.app.deadlines import Deadline
from gateway.app.settings import Settings
from gateway.app.shadow_worker import PostgresShadowStore
from gateway.app.telemetry import (
    PostgresTelemetryStore,
    RequestOutcome,
    RequestTelemetry,
)

ANALYTICS_PATH = "/v1/analytics/pareto"
FIRST_START = datetime(2026, 1, 1, tzinfo=UTC)
FIRST_END = datetime(2026, 1, 2, tzinfo=UTC)
LATER_END = datetime(2026, 1, 3, tzinfo=UTC)
EMPTY_END = datetime(2026, 1, 4, tzinfo=UTC)
PRIMARY_KEY = "analytics-primary-key"
SECONDARY_KEY = "analytics-secondary-key"


@dataclass(frozen=True)
class AnalyticsDatabase:
    url: URL
    schema: str
    settings: Settings


@pytest_asyncio.fixture
async def unseeded_analytics_database(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[AnalyticsDatabase]:
    dsn = os.environ.get("ROUTELENS_TEST_POSTGRES_URL")
    if not dsn:
        pytest.skip("Set ROUTELENS_TEST_POSTGRES_URL to a PostgreSQL asyncpg URL")

    url = make_url(dsn)
    schema = f"routelens_test_{uuid4().hex}"
    settings = Settings(
        _env_file=None,
        gateway_api_key=None,
        gateway_api_keys={
            "primary": SecretStr(PRIMARY_KEY),
            "secondary": SecretStr(SECONDARY_KEY),
        },
        postgres_user=url.username or "routelens",
        postgres_password=SecretStr(url.password or ""),
        postgres_host=url.host or "127.0.0.1",
        postgres_port=url.port or 5432,
        postgres_db=url.database or "routelens",
        redis_url=None,
        shadow_enabled=False,
    )
    # Preserve the application's real Postgres stores while isolating both in the test schema.
    monkeypatch.setattr(
        "gateway.app.PostgresTelemetryStore",
        lambda _: PostgresTelemetryStore(url, schema=schema),
    )
    monkeypatch.setattr(
        "gateway.app.PostgresAnalyticsStore",
        lambda _: PostgresAnalyticsStore(url, schema=schema),
    )

    engine = create_async_engine(url)
    try:
        async with engine.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        try:
            yield AnalyticsDatabase(url, schema, settings)
        finally:
            async with engine.begin() as connection:
                await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    finally:
        await engine.dispose()


def telemetry(
    request_id: str,
    model: str | None,
    latency: float,
    cost: str | None,
    *,
    completed_at: datetime = FIRST_START + timedelta(hours=1),
    tenant: str | None = "primary",
    outcome: RequestOutcome = "success",
    cache_hit: bool = False,
) -> RequestTelemetry:
    return RequestTelemetry(
        request_id=request_id,
        tenant_id=tenant,
        completed_at=completed_at,
        outcome=outcome,
        cache_hit=cache_hit,
        router_score=None,
        selected_tier=None,
        provider=None if cache_hit else "primary",
        model=model,
        ttft_ms=None,
        total_latency_ms=latency,
        prompt_tokens=0 if cache_hit else 8,
        completion_tokens=0 if cache_hit else 4,
        estimated_cost_usd=Decimal(cost) if cost is not None else None,
        fallback_triggered=False,
        pricing_revision="analytics-test-v1",
    )


def _requests() -> list[RequestTelemetry]:
    # The 19th of 20 latency samples is 118.125 ms. The final outlier separates
    # nearest rank from both interpolation and a maximum-based implementation.
    balanced = [telemetry("balanced-outlier", "balanced", 900, None)]
    for index in range(19):
        completed_at = FIRST_START + timedelta(hours=1)
        if index == 0:
            completed_at = FIRST_START
        elif index == 1:
            completed_at = FIRST_END - timedelta(microseconds=1)
        balanced.append(
            telemetry(
                f"balanced-{index}",
                "balanced",
                100.125 + index,
                {0: "0.00002200", 2: "0.00003800"}.get(index),
                completed_at=completed_at,
            )
        )

    return [
        telemetry("no-price-1", "no-price", 2, None),
        telemetry("dominated-1", "dominated", 75.25, "0.00002000"),
        *balanced,
        telemetry("twin-1", "balanced-twin", 118.125, "0.00003000"),
        telemetry("twin-2", "balanced-twin", 100, None),
        telemetry("budget-1", "budget", 75.25, "0.00001000"),
        telemetry("no-judge-1", "no-judge", 1, "0", cache_hit=True),
        telemetry("error", "balanced", 2_000, "1", outcome="error"),
        telemetry(
            "disconnected", "balanced", 3_000, "2", outcome="client_disconnected"
        ),
        telemetry("failed-only", "failed-only", 2, "0", outcome="error"),
        telemetry("unknown-model", None, 2, "0"),
        telemetry("unattributed", "unattributed", 1, "0", tenant=None),
        telemetry("second-balanced", "balanced", 1, "0", tenant="secondary"),
        telemetry("second-only", "tenant-exclusive", 2, "0", tenant="secondary"),
        telemetry(
            "before-window",
            "before-window",
            1,
            "0",
            completed_at=FIRST_START - timedelta(microseconds=1),
        ),
        telemetry(
            "boundary-next",
            "boundary-next",
            45.5,
            "0.00000450",
            completed_at=FIRST_END,
        ),
    ]


async def _seed(database: AnalyticsDatabase) -> None:
    telemetry_store = PostgresTelemetryStore(database.url, schema=database.schema)
    shadow_store = PostgresShadowStore(database.url, schema=database.schema)
    try:
        for record in _requests():
            await telemetry_store.persist(record)

        for request_id, model, score in (
            ("balanced-0", "balanced", 8),
            ("balanced-3", "balanced", 9),
            ("twin-1", "balanced-twin", 8),
            ("twin-2", "balanced-twin", 9),
            ("budget-1", "budget", 6),
            ("dominated-1", "dominated", 6),
            ("no-price-1", "no-price", 10),
            ("no-judge-1", "unmatched-primary", 10),
            ("error", "balanced", 0),
            ("disconnected", "balanced", 0),
            ("second-balanced", "balanced", 0),
            ("second-only", "tenant-exclusive", 10),
            ("boundary-next", "boundary-next", 7),
            ("orphan-shadow", "balanced", 0),
        ):
            await shadow_store.persist(
                request_id,
                ShadowEvalRecord(
                    primary_model=model,
                    shadow_model="shadow-model",
                    swapped_order=True,
                    judge_winner="primary" if score > 0 else "tie",
                    score_primary=score,
                    score_shadow=0,
                    judge_rationale="Seeded pairwise evaluation",
                    cost_delta_usd=Decimal("0.001"),
                ),
                Deadline(monotonic() + 5, monotonic),
            )
    finally:
        try:
            await shadow_store.close()
        finally:
            await telemetry_store.close()


@pytest_asyncio.fixture
async def analytics_database(
    unseeded_analytics_database: AnalyticsDatabase,
) -> AnalyticsDatabase:
    await _seed(unseeded_analytics_database)
    return unseeded_analytics_database


@pytest_asyncio.fixture
async def analytics_client(
    analytics_database: AnalyticsDatabase,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(analytics_database.settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        yield client
