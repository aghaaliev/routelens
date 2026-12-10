import asyncio
from dataclasses import dataclass

import httpx
import pytest
import respx
from conftest import MemoryTelemetryStore

from gateway.app import create_app
from gateway.app.circuit_breaker import BreakerOutcome, CircuitBreaker
from gateway.app.contracts import BreakerSettings, BreakerSnapshot
from gateway.app.settings import Settings
from gateway.tests.asgi import asgi_exchange

PROVIDER_URL = "https://provider.test/v1/chat/completions"
REQUEST = {
    "model": "routelens-auto",
    "messages": [{"role": "user", "content": "Say hello"}],
}


@dataclass
class Clock:
    now_ms: int = 100_000

    def __call__(self) -> float:
        return self.now_ms / 1000

    def advance(self, milliseconds: int) -> None:
        self.now_ms += milliseconds


def admit(breaker: CircuitBreaker) -> int:
    generation = breaker.admit()
    assert generation is not None
    return generation


def test_failure_streak_and_success_are_local_to_the_provider() -> None:
    clock = Clock()
    primary = CircuitBreaker(BreakerSettings(), clock)
    fallback = CircuitBreaker(BreakerSettings(), clock)

    primary.record(admit(primary), "failure")
    primary.record(admit(primary), "neutral")
    fallback.record(admit(fallback), "failure")
    assert primary.snapshot().consecutive_failures == 1
    fallback.record(admit(fallback), "success")
    primary.record(admit(primary), "failure")
    primary.record(admit(primary), "failure")

    assert primary.snapshot().state == "OPEN"
    assert fallback.snapshot() == BreakerSnapshot()
    assert fallback.admit() is not None


def test_late_completions_cannot_change_a_newer_breaker_generation() -> None:
    clock = Clock()
    breaker = CircuitBreaker(BreakerSettings(), clock)
    old_attempts = [admit(breaker) for _ in range(6)]
    for generation in old_attempts[:3]:
        breaker.record(generation, "failure")
    opened = BreakerSnapshot(
        state="OPEN", consecutive_failures=3, retry_at_ms=130_000, generation=1
    )
    breaker.record(old_attempts[3], "success")
    assert breaker.snapshot() == opened

    clock.advance(30_000)
    probe = admit(breaker)
    breaker.record(old_attempts[4], "failure")
    assert breaker.snapshot() == BreakerSnapshot(
        state="HALF_OPEN", consecutive_failures=3, generation=1
    )
    assert breaker.admit() is None

    breaker.record(probe, "success")
    breaker.record(old_attempts[5], "failure")
    assert breaker.snapshot() == BreakerSnapshot(generation=2)


@pytest.mark.parametrize("outcome", ["failure", "neutral"])
def test_unsuccessful_probe_starts_a_full_new_cooldown(outcome: BreakerOutcome) -> None:
    clock = Clock()
    breaker = CircuitBreaker(
        BreakerSettings(failure_threshold=1, cooldown_ms=800), clock
    )
    breaker.record(admit(breaker), "failure")
    clock.advance(800)
    probe = admit(breaker)
    clock.advance(240)
    breaker.record(probe, outcome)

    assert breaker.snapshot() == BreakerSnapshot(
        state="OPEN", consecutive_failures=1, retry_at_ms=101_840, generation=2
    )
    clock.advance(799)
    assert breaker.admit() is None
    clock.advance(1)
    next_probe = admit(breaker)
    assert next_probe != probe
    breaker.record(next_probe, "success")
    assert breaker.snapshot() == BreakerSnapshot(generation=3)


@pytest.mark.asyncio
async def test_open_provider_gets_only_one_probe_at_the_cooldown_boundary(
    gateway_settings: Settings, telemetry_store: MemoryTelemetryStore
) -> None:
    clock = Clock()
    app = create_app(gateway_settings, telemetry_store=telemetry_store, clock=clock)
    probe_entered = asyncio.Event()
    release_probe = asyncio.Event()
    calls = 0

    async def upstream(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls in {1, 2, 3, 5}:
            return httpx.Response(503)
        if calls == 4:
            probe_entered.set()
            await release_probe.wait()
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-provider",
                "object": "chat.completion",
                "created": 1_730_000_000,
                "model": "model-a",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello!"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):

        async def request() -> httpx.Response:
            return await client.post(
                "/v1/chat/completions",
                json=REQUEST,
                headers={"Authorization": "Bearer gateway-test-key"},
            )

        with respx.mock(assert_all_called=True) as router:
            router.post(PROVIDER_URL).mock(side_effect=upstream)
            for _ in range(3):
                assert (await request()).status_code == 503
            clock.advance(29_999)
            assert (await request()).status_code == 503
            assert calls == 3

            clock.advance(1)
            async with asyncio.TaskGroup() as tasks:
                probe = tasks.create_task(request())
                async with asyncio.timeout(2):
                    await probe_entered.wait()
                    blocked = await asyncio.gather(request(), request(), request())
                assert [response.status_code for response in blocked] == [503, 503, 503]
                assert calls == 4
                release_probe.set()

            assert probe.result().status_code == 200
            assert (await request()).status_code == 503
            assert (await request()).status_code == 200
            assert calls == 6


@pytest.mark.asyncio
async def test_disconnected_probe_releases_lease_and_starts_a_full_cooldown(
    gateway_settings: Settings, telemetry_store: MemoryTelemetryStore
) -> None:
    clock = Clock()
    settings = gateway_settings.model_copy(update={"breaker_failure_threshold": 1})
    app = create_app(settings, telemetry_store=telemetry_store, clock=clock)
    probe_entered = asyncio.Event()
    probe_cancelled = asyncio.Event()

    async def probe(_: httpx.Request) -> httpx.Response:
        probe_entered.set()
        try:
            return await asyncio.Future[httpx.Response]()
        except asyncio.CancelledError:
            probe_cancelled.set()
            raise

    async def request_status() -> int:
        async with asgi_exchange(app, REQUEST) as exchange:
            headers = await exchange.next_message()
            assert headers["type"] == "http.response.start"
            await exchange.wait_closed()
            return headers["status"]

    async with app.router.lifespan_context(app):
        with respx.mock(assert_all_called=True) as router:
            route = router.post(PROVIDER_URL).respond(503)
            assert await request_status() == 503
            clock.advance(30_000)

            route.mock(side_effect=probe)
            async with asgi_exchange(app, REQUEST) as exchange:
                await asyncio.wait_for(probe_entered.wait(), timeout=2)
                clock.advance(500)
                exchange.disconnect()
                await exchange.wait_closed()
                assert not exchange.messages

            assert probe_cancelled.is_set()
            route.respond(422)
            clock.advance(29_999)
            assert await request_status() == 503
            clock.advance(1)
            assert await request_status() == 400
