import asyncio
import os
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TypedDict, cast
from urllib.parse import parse_qs, urlsplit

import pytest
import uvicorn
from playwright.async_api import Page, Response, async_playwright, expect

from gateway.app import create_app
from gateway.app.settings import Settings
from gateway.tests.analytics_fixtures import (
    ANALYTICS_PATH,
    EMPTY_END,
    FIRST_END,
    FIRST_START,
    LATER_END,
    PRIMARY_KEY,
    AnalyticsDatabase,
)


class ModelMetrics(TypedDict):
    model: str
    p95_latency_ms: float
    mean_estimated_cost_usd: str | None
    mean_primary_score: float | None
    completed: int
    priced: int
    judged: int


class AnalyticsResult(TypedDict):
    models: list[ModelMetrics]
    frontier: list[str]


@asynccontextmanager
async def _serve_dashboard(settings: Settings) -> AsyncIterator[str]:
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(settings),
            lifespan="on",
            ws="none",
            log_level="warning",
        )
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        await task
                        pytest.fail("Uvicorn stopped before the dashboard was ready")
                    await asyncio.sleep(0.01)
            yield f"http://{host}:{port}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=10)


def _is_analytics_response(response: Response) -> bool:
    return (
        response.request.method == "GET"
        and urlsplit(response.url).path == ANALYTICS_PATH
    )


async def _refresh(page: Page, start: datetime, end: datetime) -> AnalyticsResult:
    await page.get_by_label("Start date (UTC)").fill(start.date().isoformat())
    await page.get_by_label("End date (UTC)").fill(end.date().isoformat())
    async with page.expect_response(_is_analytics_response) as received:
        await page.get_by_role("button", name="Refresh").click()
    response = await received.value
    assert response.ok, await response.text()
    assert (
        await response.request.header_value("authorization") == f"Bearer {PRIMARY_KEY}"
    )
    assert parse_qs(urlsplit(response.url).query) == {
        "start": [start.isoformat().replace("+00:00", "Z")],
        "end": [end.isoformat().replace("+00:00", "Z")],
    }
    return cast(AnalyticsResult, await response.json())


def _pareto_status(metrics: ModelMetrics, frontier: list[str]) -> str:
    if metrics["model"] in frontier:
        return "Pareto-optimal"
    if (
        metrics["mean_estimated_cost_usd"] is None
        or metrics["mean_primary_score"] is None
    ):
        return "Incomplete"
    return "Dominated"


async def _check_rendered_metrics(page: Page, result: AnalyticsResult) -> None:
    await expect(page.locator("#model-count")).to_have_text(str(len(result["models"])))
    await expect(page.locator("#frontier-count")).to_have_text(
        str(len(result["frontier"]))
    )
    total_completed = sum(metrics["completed"] for metrics in result["models"])
    await expect(page.locator("#completion-count")).to_have_text(str(total_completed))

    table = page.get_by_role("table", name="Model metrics")
    await expect(table).to_be_visible()
    rows = table.locator("tbody tr")
    await expect(rows).to_have_count(len(result["models"]))
    for index, metrics in enumerate(result["models"]):
        cells = rows.nth(index).locator("th, td")
        await expect(cells.nth(0)).to_have_text(metrics["model"])
        await expect(cells.nth(1)).to_have_text(
            _pareto_status(metrics, result["frontier"])
        )
        expected_values = (
            metrics["p95_latency_ms"],
            metrics["mean_estimated_cost_usd"],
            metrics["mean_primary_score"],
            metrics["completed"],
            metrics["priced"],
            metrics["judged"],
        )
        actual_values = (await cells.all_inner_texts())[2:]
        for actual, expected in zip(actual_values, expected_values, strict=True):
            if expected is None:
                assert actual == "—"
            else:
                # Compare numeric values without rounding either the API value or the UI.
                assert Decimal(actual) == Decimal(str(expected))

    chart = page.get_by_role("region", name="Cost and quality")
    await expect(chart).to_be_visible()
    markers = chart.locator('[data-frontier="true"]')
    await expect(markers).to_have_count(len(result["frontier"]))
    for model_id in result["frontier"]:
        await expect(
            markers.and_(chart.get_by_label(model_id, exact=True))
        ).to_be_visible()


@pytest.mark.asyncio
async def test_dashboard_refreshes_utc_ranges_and_displays_real_api_metrics(
    analytics_database: AnalyticsDatabase,
) -> None:
    async with (
        _serve_dashboard(analytics_database.settings) as base_url,
        async_playwright() as playwright,
    ):
        browser = await playwright.chromium.launch(
            executable_path=os.environ.get("ROUTELENS_TEST_CHROMIUM_EXECUTABLE")
        )
        try:
            # A non-UTC browser makes accidental local-midnight conversion observable.
            page = await browser.new_page(timezone_id="America/Los_Angeles")
            dashboard = await page.goto(f"{base_url}/dashboard")
            assert dashboard is not None and dashboard.ok
            await page.get_by_label("Gateway API key").fill(PRIMARY_KEY)

            first = await _refresh(page, FIRST_START, FIRST_END)
            assert len(first["models"]) == 6
            assert first["frontier"] == ["balanced", "balanced-twin", "budget"]
            await _check_rendered_metrics(page, first)
            balanced = next(
                model for model in first["models"] if model["model"] == "balanced"
            )
            await page.get_by_role("button", name="balanced", exact=True).focus()
            await expect(page.locator("#point-detail")).to_have_text(
                "balanced · Pareto-optimal"
                f" · {balanced['mean_estimated_cost_usd']} USD mean cost"
                f" · {balanced['mean_primary_score']}/10 mean quality"
                f" · {balanced['p95_latency_ms']} ms p95 latency"
            )

            later = await _refresh(page, FIRST_END, LATER_END)
            assert [metrics["model"] for metrics in later["models"]] == [
                "boundary-next"
            ]
            assert later["frontier"] == ["boundary-next"]
            await _check_rendered_metrics(page, later)

            incomplete = await _refresh(
                page, FIRST_START - timedelta(days=1), FIRST_START
            )
            assert [metrics["model"] for metrics in incomplete["models"]] == [
                "before-window"
            ]
            assert incomplete["frontier"] == []
            await _check_rendered_metrics(page, incomplete)
            empty_chart = page.get_by_text(
                "No models have both pricing and quality measurements."
            )
            await expect(empty_chart).to_be_visible()

            empty = await _refresh(page, LATER_END, EMPTY_END)
            assert empty["models"] == []
            assert empty["frontier"] == []
            empty_state = page.get_by_text("No completed requests in this date range.")
            await expect(empty_state).to_be_visible()
            await expect(page.get_by_role("table", name="Model metrics")).to_be_hidden()
            await expect(page.locator('[data-frontier="true"]')).to_have_count(0)
        finally:
            await browser.close()
