import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import uuid4

import pytest
import pytest_asyncio
from redis.asyncio import Redis


@dataclass(frozen=True)
class ShadowRedis:
    client: Redis
    stream: str
    group: str
    url: str


@pytest_asyncio.fixture(name="shadow_redis")
async def shadow_redis() -> AsyncIterator[ShadowRedis]:
    url = os.environ.get("ROUTELENS_TEST_REDIS_URL")
    if not url:
        pytest.skip("Set ROUTELENS_TEST_REDIS_URL to a Redis URL for this test")

    suffix = uuid4().hex
    stream = f"routelens:test:shadow:{suffix}"
    async with Redis.from_url(url) as client:
        try:
            yield ShadowRedis(client, stream, f"shadow-test-{suffix}", url)
        finally:
            await client.delete(stream)
