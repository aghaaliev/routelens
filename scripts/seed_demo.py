"""Seed seven UTC calendar dates of synthetic RouteLens traffic and judgments."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from math import log
from random import Random
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import Table
from sqlalchemy.dialects.postgresql import Insert, insert
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine

from gateway.app.contracts import JudgeWinner, ShadowEvalRecord, Tier
from gateway.app.pricing import ModelRates, PricingTable
from gateway.app.settings import Settings
from gateway.app.shadow_worker import SHADOW_EVALUATIONS, prepare_shadow_evaluations
from gateway.app.telemetry import (
    REQUEST_TELEMETRY,
    RequestOutcome,
    RequestTelemetry,
    prepare_request_telemetry,
)

DEMO_REVISION = "routelens-demo-v1"
DAILY_TRAFFIC_PERCENT = (15, 16, 17, 18, 12, 10, 12)


@dataclass(frozen=True)
class ModelProfile:
    name: str
    tier: Tier
    completions: int
    judgments: int
    cache_rate: float
    complexity: tuple[float, float]
    prompt_tokens: int
    output_tokens: int
    ttft_ms: float
    tokens_per_second: float
    quality: float


FAST = ModelProfile(
    name="tier-1-fast-mini",
    tier="tier_1",
    completions=1000,
    judgments=200,
    cache_rate=0.16,
    complexity=(0.04, 0.32),
    prompt_tokens=220,
    output_tokens=72,
    ttft_ms=140,
    tokens_per_second=135,
    quality=7.55,
)
MID = ModelProfile(
    name="tier-2-balanced",
    tier="tier_2",
    completions=400,
    judgments=80,
    cache_rate=0.08,
    complexity=(0.33, 0.66),
    prompt_tokens=630,
    output_tokens=175,
    ttft_ms=360,
    tokens_per_second=95,
    quality=8.88,
)
HEAVY = ModelProfile(
    name="tier-3-heavy-reasoning",
    tier="tier_3",
    completions=200,
    judgments=40,
    cache_rate=0.03,
    complexity=(0.67, 0.99),
    prompt_tokens=1280,
    output_tokens=385,
    ttft_ms=1030,
    tokens_per_second=56,
    quality=10.30,
)
LEGACY = ModelProfile(
    name="legacy-general-v1",
    tier="tier_2",
    completions=200,
    judgments=40,
    cache_rate=0.04,
    complexity=(0.33, 0.66),
    prompt_tokens=690,
    output_tokens=205,
    ttft_ms=590,
    tokens_per_second=72,
    quality=7.55,
)
ROUTED_MODELS = {profile.tier: profile for profile in (FAST, MID, HEAVY)}
# Preserve the three original request ID groups. The retired Tier 2 model gets its own.
DEMO_MODELS = {**ROUTED_MODELS, LEGACY.name: LEGACY}

DEMO_RATES = {
    FAST.name: ModelRates.model_validate(
        {"prompt_usd_per_million": "0.30", "completion_usd_per_million": "1.20"}
    ),
    MID.name: ModelRates.model_validate(
        {"prompt_usd_per_million": "1.20", "completion_usd_per_million": "4.80"}
    ),
    HEAVY.name: ModelRates.model_validate(
        {"prompt_usd_per_million": "2.50", "completion_usd_per_million": "10.00"}
    ),
    LEGACY.name: ModelRates.model_validate(
        {"prompt_usd_per_million": "2.20", "completion_usd_per_million": "6.90"}
    ),
}
PRICING = PricingTable(
    revision=DEMO_REVISION,
    providers={"primary": DEMO_RATES, "fallback": DEMO_RATES},
)


def cost(model: str, prompt: int, output: int, provider: str = "primary") -> Decimal:
    estimate = PRICING.estimate_cost(provider, model, prompt, output)
    if estimate is None:
        raise ValueError(f"Missing demo pricing for {provider}/{model}")
    return estimate


def request_record(
    rng: Random,
    profile: ModelProfile,
    request_id: str,
    tenant: str,
    completed_at: datetime,
    outcome: RequestOutcome,
) -> RequestTelemetry:
    cache_hit = outcome == "success" and rng.random() < profile.cache_rate
    streamed = not cache_hit and rng.random() < 0.62
    fallback = not cache_hit and rng.random() < 0.025
    provider = "fallback" if fallback else "primary"
    looked_up = cache_hit or (not streamed and rng.random() < 0.8)
    similarity = None
    if cache_hit:
        similarity = 1.0 if rng.random() < 0.6 else round(rng.uniform(0.95, 0.999), 4)
    elif looked_up and rng.random() < 0.35:
        similarity = round(rng.uniform(0.88, 0.99), 4)

    prompt = max(1, round(rng.lognormvariate(log(profile.prompt_tokens), 0.50)))
    output = max(1, round(rng.lognormvariate(log(profile.output_tokens), 0.43)))
    ttft = rng.lognormvariate(log(profile.ttft_ms), 0.30) + prompt * 0.04
    if fallback:
        # The failed or skipped first attempt incurred no simulated token charge.
        ttft += rng.uniform(120, 330)
    duration = ttft + 1000 * output / rng.lognormvariate(
        log(profile.tokens_per_second), 0.24
    )
    duration = min(duration, 119_000 if streamed else 11_900)
    if cache_hit:
        duration = rng.uniform(0.5, 2.4) if similarity == 1.0 else rng.uniform(8, 27)
    elif outcome != "success":
        duration = rng.uniform(120, 4500)

    successful = outcome == "success"
    estimated_cost = None
    if successful:
        estimated_cost = (
            Decimal(0) if cache_hit else cost(profile.name, prompt, output, provider)
        )
    return RequestTelemetry(
        request_id=request_id,
        tenant_id=tenant,
        completed_at=completed_at,
        outcome=outcome,
        cache_hit=cache_hit,
        cache_similarity=similarity,
        cache_guard_passed=cache_hit if looked_up else None,
        router_score=None if cache_hit else round(rng.uniform(*profile.complexity), 4),
        selected_tier=None if cache_hit else profile.tier,
        router_reason=None if cache_hit else "onnx_score",
        router_latency_ms=None if cache_hit else round(rng.uniform(0.6, 4.0), 2),
        provider=None if cache_hit else provider,
        model=profile.name,
        ttft_ms=round(ttft, 1) if streamed and successful else None,
        total_latency_ms=round(duration, 1),
        prompt_tokens=0 if cache_hit else prompt if successful else None,
        completion_tokens=0 if cache_hit else output if successful else None,
        estimated_cost_usd=estimated_cost,
        fallback_triggered=fallback,
        pricing_revision=PRICING.revision,
    )


def pairwise_record(
    rng: Random, primary: ModelProfile, request: RequestTelemetry
) -> ShadowEvalRecord:
    # Use the active tiers as shadow candidates to retain the original judgment samples.
    shadow = rng.choice([profile for profile in ROUTED_MODELS.values() if profile != primary])
    assert request.prompt_tokens is not None and request.completion_tokens is not None
    assert request.estimated_cost_usd is not None and request.router_score is not None
    shadow_output = max(
        1,
        round(
            request.completion_tokens
            * shadow.output_tokens
            / primary.output_tokens
            * rng.uniform(0.85, 1.15)
        ),
    )
    difficulty = 1.2 * request.router_score + rng.gauss(0, 0.4)
    primary_score = round(
        min(10, max(0, primary.quality - difficulty + rng.gauss(0, 0.65)))
    )
    shadow_score = round(
        min(10, max(0, shadow.quality - difficulty + rng.gauss(0, 0.65)))
    )
    winner: JudgeWinner = "tie"
    if primary_score > shadow_score:
        winner = "primary"
    elif shadow_score > primary_score:
        winner = "shadow"
    rationales = {
        "primary": "Synthetic judgment favors the primary answer on task completeness.",
        "shadow": "Synthetic judgment favors the shadow answer on task completeness.",
        "tie": "Synthetic judgment scores both answers equally on task completeness.",
    }
    return ShadowEvalRecord(
        primary_model=primary.name,
        shadow_model=shadow.name,
        swapped_order=bool(rng.getrandbits(1)),
        judge_winner=winner,
        score_primary=primary_score,
        score_shadow=shadow_score,
        judge_rationale=rationales[winner],
        cost_delta_usd=cost(shadow.name, request.prompt_tokens, shadow_output)
        - request.estimated_cost_usd,
    )


def demo_rows(
    tenant: str, now: datetime
) -> tuple[list[RequestTelemetry], dict[str, ShadowEvalRecord]]:
    rng = Random(38)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    # Round the current limit so immediate reruns use the same sample timestamps.
    end = max(today, now.replace(second=0, microsecond=0))
    if end == today:
        end = now
    start = today - timedelta(days=len(DAILY_TRAFFIC_PERCENT) - 1)
    namespace = f"{DEMO_REVISION}:{uuid5(NAMESPACE_URL, tenant).hex}"
    requests: list[RequestTelemetry] = []
    pairs: dict[str, ShadowEvalRecord] = {}

    for model_key, profile in DEMO_MODELS.items():
        successful: list[RequestTelemetry] = []
        for day, percent in enumerate(DAILY_TRAFFIC_PERCENT):
            day_start = start + timedelta(days=day)
            day_length = min(timedelta(days=1), end - day_start)
            for index in range(profile.completions * percent // 100):
                request_id = f"{namespace}:{model_key}:{day}:{index}"
                completed_at = day_start + day_length * rng.betavariate(3.4, 2.1)
                successful.append(
                    request_record(
                        rng, profile, request_id, tenant, completed_at, "success"
                    )
                )
        requests.extend(successful)
        for request in rng.sample(
            [record for record in successful if not record.cache_hit], profile.judgments
        ):
            pairs[request.request_id] = pairwise_record(rng, profile, request)

        for index in range(profile.completions // 50):
            request_id = f"{namespace}:{model_key}:failed:{index}"
            outcome: RequestOutcome = (
                "client_disconnected" if index % 3 == 0 else "error"
            )
            completed_at = start + (end - start) * rng.random()
            requests.append(
                request_record(rng, profile, request_id, tenant, completed_at, outcome)
            )
    return requests, pairs


def upsert(table: Table) -> Insert:
    statement = insert(table)
    return statement.on_conflict_do_update(
        index_elements=[table.c.request_id],
        set_={
            column.name: statement.excluded[column.name]
            for column in table.c
            if column.name != "request_id"
        },
    )


async def seed(url: URL, tenant: str) -> tuple[list[RequestTelemetry], int]:
    engine = create_async_engine(
        url, connect_args={"timeout": 5, "command_timeout": 10}, hide_parameters=True
    )
    try:
        async with engine.begin() as connection:
            await prepare_request_telemetry(connection)
            await prepare_shadow_evaluations(connection)
            requests, pairs = demo_rows(tenant, datetime.now(UTC))
            await connection.execute(
                upsert(REQUEST_TELEMETRY), [asdict(row) for row in requests]
            )
            await connection.execute(
                upsert(SHADOW_EVALUATIONS),
                [
                    dict(request_id=request_id, **pair.model_dump())
                    for request_id, pair in pairs.items()
                ],
            )
        return requests, len(pairs)
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tenant", help="Tenant ID when multiple gateway keys are configured"
    )
    args = parser.parse_args()
    settings = Settings()
    credentials = settings.tenant_credentials()
    tenant = args.tenant
    if tenant is None:
        if len(credentials) > 1:
            parser.error(
                "Pass --tenant with a tenant ID from ROUTELENS_GATEWAY_API_KEYS"
            )
        tenant = next(iter(credentials), "default")
    if not tenant.strip() or (credentials and tenant not in credentials):
        parser.error("The tenant must match a configured gateway credential")

    url = settings.postgres_url()
    if url is None:
        parser.error("Set POSTGRES_PASSWORD in .env or the environment")
    try:
        requests, pair_count = asyncio.run(seed(url, tenant))
    except (OSError, TimeoutError, SQLAlchemyError) as error:
        parser.exit(
            1,
            f"Demo seed failed ({type(error).__name__}). Check PostgreSQL and its credentials.\n",
        )

    successful = [request for request in requests if request.outcome == "success"]
    provider_served = [request for request in successful if not request.cache_hit]
    baseline, routed = Decimal(0), Decimal(0)
    for record in provider_served:
        assert record.prompt_tokens is not None and record.completion_tokens is not None
        assert record.estimated_cost_usd is not None
        baseline += cost(HEAVY.name, record.prompt_tokens, record.completion_tokens)
        routed += record.estimated_cost_usd
    savings = (baseline - routed) / baseline
    print(
        f"Seeded {len(requests):,} synthetic requests ({len(successful):,} completed, "
        f"{len(successful) - len(provider_served):,} cache hits) and {pair_count:,} pairwise "
        f"judgments for tenant {tenant!r}."
    )
    print(
        f"Demo provider cost: ${routed:.2f} vs ${baseline:.2f} at Tier 3 rates "
        f"({savings:.1%} savings on the same synthetic tokens, excluding cached requests)."
    )


if __name__ == "__main__":
    main()
