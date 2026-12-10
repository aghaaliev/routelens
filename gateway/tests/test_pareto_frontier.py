from dataclasses import replace
from decimal import Decimal

import httpx
import pytest

from gateway.app.analytics import ModelAggregate, pareto_frontier
from gateway.tests.analytics_fixtures import (
    ANALYTICS_PATH,
    FIRST_END,
    FIRST_START,
    PRIMARY_KEY,
)


@pytest.mark.asyncio
async def test_persisted_frontier_keeps_ties_and_orders_models_stably(
    analytics_client: httpx.AsyncClient,
) -> None:
    params = {"start": FIRST_START.isoformat(), "end": FIRST_END.isoformat()}
    headers = {"Authorization": f"Bearer {PRIMARY_KEY}"}
    response = await analytics_client.get(
        ANALYTICS_PATH, params=params, headers=headers
    )
    assert response.status_code == 200
    payload = response.json()
    assert [row["model"] for row in payload["models"]] == [
        "balanced",
        "balanced-twin",
        "budget",
        "dominated",
        "no-judge",
        "no-price",
    ]
    assert payload["frontier"] == ["balanced", "balanced-twin", "budget"]

    models = {row["model"]: row for row in payload["models"]}
    balanced = models["balanced"]
    twin = models["balanced-twin"]
    budget = models["budget"]
    dominated = models["dominated"]
    for metric in ("mean_primary_score", "p95_latency_ms"):
        assert balanced[metric] == twin[metric]
    assert Decimal(balanced["mean_estimated_cost_usd"]) == Decimal(
        twin["mean_estimated_cost_usd"]
    )
    assert budget["mean_primary_score"] == dominated["mean_primary_score"]
    assert budget["p95_latency_ms"] == dominated["p95_latency_ms"]
    assert Decimal(budget["mean_estimated_cost_usd"]) < Decimal(
        dominated["mean_estimated_cost_usd"]
    )
    assert models["no-judge"]["mean_primary_score"] is None
    assert models["no-price"]["mean_estimated_cost_usd"] is None

    repeated = await analytics_client.get(
        ANALYTICS_PATH, params=params, headers=headers
    )
    assert repeated.status_code == 200
    assert repeated.json() == payload


@pytest.mark.parametrize(
    ("cost", "score", "latency"),
    [
        (Decimal("0.019"), 50, 100.0),
        (Decimal("0.020"), 51, 100.0),
        (Decimal("0.020"), 50, 99.0),
    ],
    ids=["lower-cost", "higher-quality", "lower-latency"],
)
def test_one_strict_improvement_is_enough_to_dominate(
    cost: Decimal, score: int, latency: float
) -> None:
    baseline = ModelAggregate(
        model="baseline",
        p95_latency_ms=100.0,
        completed=10,
        priced=10,
        judged=10,
        total_estimated_cost_usd=Decimal("0.020"),
        total_primary_score=50,
    )
    improved = replace(
        baseline,
        model="improved",
        total_estimated_cost_usd=cost,
        total_primary_score=score,
        p95_latency_ms=latency,
    )

    assert pareto_frontier([baseline, improved]) == ["improved"]


def test_equal_means_from_different_sample_sizes_keep_both_models() -> None:
    first = ModelAggregate(
        model="alpha",
        p95_latency_ms=10.0,
        completed=3,
        priced=3,
        judged=3,
        total_estimated_cost_usd=Decimal("0.00000001"),
        total_primary_score=4,
    )
    second = ModelAggregate(
        model="zeta",
        p95_latency_ms=10.0,
        completed=6,
        priced=6,
        judged=6,
        total_estimated_cost_usd=Decimal("0.00000002"),
        total_primary_score=8,
    )

    assert pareto_frontier([second, first]) == ["alpha", "zeta"]


def test_dominance_uses_unrounded_means() -> None:
    count = 10**18
    best = ModelAggregate(
        model="best",
        p95_latency_ms=10.0,
        completed=count,
        priced=count,
        judged=count,
        total_estimated_cost_usd=Decimal("10000000000.00000000"),
        total_primary_score=8 * count + 1,
    )
    higher_cost = replace(best, model="higher-cost", priced=count - 1)
    lower_quality = replace(best, model="lower-quality", total_primary_score=8 * count)

    assert pareto_frontier([higher_cost, lower_quality, best]) == ["best"]
