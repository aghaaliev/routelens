from datetime import datetime, timedelta, timezone
from decimal import Decimal

import httpx
import pytest

from gateway.app import create_app
from gateway.app.telemetry import PostgresTelemetryStore
from gateway.tests.analytics_fixtures import (
    ANALYTICS_PATH,
    EMPTY_END,
    FIRST_END,
    FIRST_START,
    LATER_END,
    PRIMARY_KEY,
    SECONDARY_KEY,
    AnalyticsDatabase,
    telemetry,
)

AUTHORIZATION = {"Authorization": f"Bearer {PRIMARY_KEY}"}
FIRST_WINDOW = {"start": FIRST_START.isoformat(), "end": FIRST_END.isoformat()}


@pytest.mark.asyncio
async def test_analytics_aggregates_only_successful_in_window_requests(
    analytics_client: httpx.AsyncClient,
) -> None:
    response = await analytics_client.get(
        ANALYTICS_PATH, params=FIRST_WINDOW, headers=AUTHORIZATION
    )
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    result = response.json()
    assert datetime.fromisoformat(result["start"]) == FIRST_START
    assert datetime.fromisoformat(result["end"]) == FIRST_END

    models = {point["model"]: point for point in result["models"]}
    expected = {
        "balanced": (118.125, "0.00003000", 8.5, 20, 2, 2),
        "balanced-twin": (118.125, "0.00003000", 8.5, 2, 1, 2),
        "budget": (75.25, "0.00001000", 6, 1, 1, 1),
        "dominated": (75.25, "0.00002000", 6, 1, 1, 1),
        "no-judge": (1, "0", None, 1, 1, 0),
        "no-price": (2, None, 10, 1, 0, 1),
    }
    assert set(models) == set(expected)
    for model, (latency, cost, score, completed, priced, judged) in expected.items():
        point = models[model]
        assert point["p95_latency_ms"] == latency
        if cost is None:
            assert point["mean_estimated_cost_usd"] is None
        else:
            assert isinstance(point["mean_estimated_cost_usd"], str)
            assert Decimal(point["mean_estimated_cost_usd"]) == Decimal(cost)
        assert point["mean_primary_score"] == score
        assert point["completed"] == completed
        assert point["priced"] == priced
        assert point["judged"] == judged


@pytest.mark.asyncio
async def test_authentication_isolates_same_model_rows_between_tenants(
    analytics_client: httpx.AsyncClient,
) -> None:
    response = await analytics_client.get(
        ANALYTICS_PATH,
        params=FIRST_WINDOW,
        headers={
            "Authorization": f"Bearer {SECONDARY_KEY}",
            "X-Tenant-ID": "primary",
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert [point["model"] for point in result["models"]] == [
        "balanced",
        "tenant-exclusive",
    ]
    balanced = result["models"][0]
    assert balanced["p95_latency_ms"] == 1
    assert Decimal(balanced["mean_estimated_cost_usd"]) == 0
    assert balanced["mean_primary_score"] == 0
    assert balanced["completed"] == balanced["priced"] == balanced["judged"] == 1
    assert result["frontier"] == ["balanced", "tenant-exclusive"]


@pytest.mark.asyncio
async def test_utc_window_offsets_and_adjacent_ranges(
    analytics_client: httpx.AsyncClient,
) -> None:
    offset = timezone(timedelta(hours=-5, minutes=-30))
    offset_response = await analytics_client.get(
        ANALYTICS_PATH,
        params={
            "start": FIRST_START.astimezone(offset).isoformat(),
            "end": FIRST_END.astimezone(offset).isoformat(),
        },
        headers=AUTHORIZATION,
    )
    utc_response = await analytics_client.get(
        ANALYTICS_PATH, params=FIRST_WINDOW, headers=AUTHORIZATION
    )
    assert offset_response.status_code == utc_response.status_code == 200
    assert offset_response.json() == utc_response.json()

    later_response = await analytics_client.get(
        ANALYTICS_PATH,
        params={"start": FIRST_END.isoformat(), "end": LATER_END.isoformat()},
        headers=AUTHORIZATION,
    )
    assert later_response.status_code == 200
    later = later_response.json()
    (point,) = later["models"]
    assert point["model"] == "boundary-next"
    assert point["p95_latency_ms"] == 45.5
    assert Decimal(point["mean_estimated_cost_usd"]) == Decimal("0.00000450")
    assert point["mean_primary_score"] == 7
    assert point["completed"] == point["priced"] == point["judged"] == 1
    assert later["frontier"] == ["boundary-next"]

    empty_response = await analytics_client.get(
        ANALYTICS_PATH,
        params={"start": LATER_END.isoformat(), "end": EMPTY_END.isoformat()},
        headers=AUTHORIZATION,
    )
    assert empty_response.status_code == 200
    assert empty_response.json()["models"] == empty_response.json()["frontier"] == []


@pytest.mark.asyncio
async def test_analytics_requires_a_valid_bearer_credential(
    analytics_client: httpx.AsyncClient,
) -> None:
    for headers in (
        [],
        [("Authorization", "Bearer invalid")],
        [("Authorization", f"Basic {PRIMARY_KEY}")],
        [("Authorization", f"Bearer {PRIMARY_KEY}")] * 2,
    ):
        response = await analytics_client.get(ANALYTICS_PATH, headers=headers)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
        assert response.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.asyncio
async def test_analytics_requires_two_valid_ordered_timestamps(
    analytics_client: httpx.AsyncClient,
) -> None:
    for params, field in (
        ({"end": FIRST_WINDOW["end"]}, "start"),
        ({"start": FIRST_WINDOW["start"]}, "end"),
        ({**FIRST_WINDOW, "start": "2026-01-01T00:00:00"}, "start"),
        ({**FIRST_WINDOW, "start": "2026-02-30T00:00:00Z"}, "start"),
        ({**FIRST_WINDOW, "end": "2026-01-02"}, "end"),
        ({**FIRST_WINDOW, "end": "2026-01-01T01:00:00+01:00"}, "end"),
        ({**FIRST_WINDOW, "end": "2025-12-31T00:00:00Z"}, "end"),
        ([*FIRST_WINDOW.items(), ("start", FIRST_WINDOW["start"])], "start"),
    ):
        response = await analytics_client.get(
            ANALYTICS_PATH, params=params, headers=AUTHORIZATION
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_request"
        assert response.json()["error"]["param"] == field


@pytest.mark.asyncio
async def test_analytics_reads_before_telemetry_or_shadow_tables_exist(
    unseeded_analytics_database: AnalyticsDatabase,
) -> None:
    database = unseeded_analytics_database
    app = create_app(database.settings)
    store = PostgresTelemetryStore(database.url, schema=database.schema)
    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
            ) as client,
        ):
            fresh = await client.get(
                ANALYTICS_PATH, params=FIRST_WINDOW, headers=AUTHORIZATION
            )
            assert fresh.status_code == 200
            assert fresh.json()["models"] == fresh.json()["frontier"] == []

            await store.persist(telemetry("first-completion", "unjudged", 11, "0.1"))
            with_telemetry = await client.get(
                ANALYTICS_PATH, params=FIRST_WINDOW, headers=AUTHORIZATION
            )
            assert with_telemetry.status_code == 200
            (point,) = with_telemetry.json()["models"]
            assert point["model"] == "unjudged"
            assert point["completed"] == point["priced"] == 1
            assert point["judged"] == 0
            assert point["mean_primary_score"] is None
            assert with_telemetry.json()["frontier"] == []
    finally:
        await store.close()
