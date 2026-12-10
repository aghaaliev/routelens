"""RouteLens ASGI entry point."""

from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from hashlib import sha256
from json import dumps
from time import monotonic

import httpx
from fastapi import FastAPI, Request
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from starlette.responses import JSONResponse, Response

from .analytics import PostgresAnalyticsStore
from .analytics import router as analytics_router
from .cache import CompletionCache
from .chat import ChatResponse, ChatService, ProviderCandidate
from .circuit_breaker import CircuitBreaker
from .contracts import APIError, APIErrorEnvelope, BreakerSettings
from .dashboard import router as dashboard_router
from .embedding import OnnxEmbedder
from .pricing import PricingTable
from .provider import OpenAIProvider
from .router import ComplexityRouter
from .settings import Settings, TenantAuthenticator, UpstreamSettings
from .shadow_enqueue import ShadowEnqueuer
from .shadow_judge import ShadowEvaluator
from .shadow_worker import PostgresShadowStore, ShadowWorker
from .telemetry import PostgresTelemetryStore, TelemetryHandoff, TelemetryStore


def _cache_policy_revision(
    config: Settings, router: ComplexityRouter, upstreams: tuple[UpstreamSettings, ...]
) -> str:
    policy = (
        config.cache_policy_revision,
        router.artifact_digest,
        config.router_timeout_ms,
        [(upstream.name, upstream.base_url, upstream.models) for upstream in upstreams],
    )
    return sha256(dumps(policy, sort_keys=True).encode()).hexdigest()


async def _start_shadow(
    config: Settings,
    upstreams: tuple[UpstreamSettings, ...],
    pricing: PricingTable | None,
    clock: Callable[[], float],
    stack: AsyncExitStack,
) -> ShadowEnqueuer:
    redis_url, postgres_url = config.redis_url, config.postgres_url()
    if redis_url is None or postgres_url is None:
        raise ValueError("shadow evaluation requires Redis and PostgreSQL")

    (shadow_upstream, shadow_model), (judge_upstream, judge_model) = (
        config.shadow_targets(upstreams)
    )
    client = await stack.enter_async_context(httpx.AsyncClient(timeout=None))
    shadow_provider, judge_provider = (
        OpenAIProvider(
            client,
            name=upstream.name,
            model=model,
            base_url=upstream.base_url,
            api_key=upstream.api_key.get_secret_value(),
        )
        for upstream, model in (
            (shadow_upstream, shadow_model),
            (judge_upstream, judge_model),
        )
    )
    store = PostgresShadowStore(postgres_url)
    stack.push_async_callback(store.close)
    # Retrying XADD after a lost reply could insert the same completion twice.
    publisher = Redis.from_url(str(redis_url), retry=Retry(NoBackoff(), 0))
    stack.push_async_callback(publisher.aclose)
    consumer = Redis.from_url(
        str(redis_url),
        socket_connect_timeout=2,
        socket_timeout=5,
        retry=Retry(NoBackoff(), 0),
    )
    stack.push_async_callback(consumer.aclose)
    worker = ShadowWorker(
        consumer,
        store,
        ShadowEvaluator(shadow_provider, judge_provider, pricing, config),
        stream=config.shadow_stream,
        group=config.shadow_consumer_group,
        timeout_ms=config.shadow_job_timeout_ms,
        clock=clock,
    )
    await worker.start()
    stack.push_async_callback(worker.close)
    return ShadowEnqueuer(
        publisher,
        stream=config.shadow_stream,
        shadow_provider=shadow_upstream.name,
        shadow_model=shadow_model,
        sample_rate=config.shadow_sample_rate,
        timeout_ms=config.shadow_enqueue_timeout_ms,
        clock=clock,
        pricing=pricing,
    )


def create_app(
    settings: Settings | None = None,
    *,
    telemetry_store: TelemetryStore | None = None,
    clock: Callable[[], float] = monotonic,
    cache: CompletionCache | None = None,
    shadow: ShadowEnqueuer | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        config = settings if settings is not None else Settings()
        async with AsyncExitStack() as stack:
            authenticator = TenantAuthenticator(config.tenant_credentials())
            application.state.tenant_authenticator = authenticator
            stack.callback(setattr, application.state, "tenant_authenticator", None)
            store = telemetry_store
            if (url := config.postgres_url()) is not None:
                analytics_store = PostgresAnalyticsStore(url)
                stack.push_async_callback(analytics_store.close)
                application.state.analytics_store = analytics_store
                stack.callback(setattr, application.state, "analytics_store", None)
                if store is None:
                    postgres_store = PostgresTelemetryStore(url)
                    stack.push_async_callback(postgres_store.close)
                    store = postgres_store

            if store is None:
                yield
                return

            pricing = (
                PricingTable.from_file(config.pricing_file)
                if config.pricing_file
                else None
            )
            router = await ComplexityRouter.load(
                config.router_model_path,
                timeout_ms=config.router_timeout_ms,
                clock=clock,
            )
            stack.callback(router.close)

            upstreams = config.upstreams()
            completion_cache = cache
            if completion_cache is None and config.redis_url is not None:
                embedder = await OnnxEmbedder.load(
                    config.embedding_model_path if config.qdrant_url else None
                )
                stack.callback(embedder.close)
                completion_cache = CompletionCache.open(
                    config,
                    policy_revision=_cache_policy_revision(config, router, upstreams),
                    embedder=embedder,
                )
                stack.push_async_callback(completion_cache.close)

            breaker_settings = BreakerSettings(
                failure_threshold=config.breaker_failure_threshold,
                cooldown_ms=config.breaker_cooldown_ms,
            )
            candidates = []
            for upstream in upstreams:
                client = await stack.enter_async_context(
                    httpx.AsyncClient(timeout=None)
                )
                candidates.append(
                    ProviderCandidate(
                        models={
                            tier: OpenAIProvider(
                                client,
                                name=upstream.name,
                                model=model,
                                base_url=upstream.base_url,
                                api_key=upstream.api_key.get_secret_value(),
                            )
                            for tier, model in upstream.models.items()
                        },
                        breaker=CircuitBreaker(breaker_settings, clock),
                        is_fallback=upstream.name == "fallback",
                    )
                )

            handoff = TelemetryHandoff(config.telemetry_capacity, store)
            await handoff.start()
            stack.push_async_callback(handoff.close)

            enqueuer = shadow
            if enqueuer is None and config.shadow_enabled:
                enqueuer = await _start_shadow(config, upstreams, pricing, clock, stack)
            if enqueuer is not None:
                stack.push_async_callback(enqueuer.close)

            application.state.telemetry = handoff
            application.state.chat_service = ChatService(
                settings=config,
                authenticator=authenticator,
                candidates=tuple(candidates),
                router=router,
                telemetry=handoff,
                pricing=pricing,
                clock=clock,
                cache=completion_cache,
                shadow=enqueuer,
            )
            try:
                yield
            finally:
                application.state.chat_service = None

    application = FastAPI(title="RouteLens", lifespan=lifespan)
    application.state.chat_service = None
    application.state.tenant_authenticator = None
    application.state.analytics_store = None
    application.include_router(analytics_router)
    application.include_router(dashboard_router)

    @application.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/v1/chat/completions", response_model=None)
    async def chat_completion(request: Request) -> Response:
        service: ChatService | None = request.app.state.chat_service
        if service is not None:
            return ChatResponse(request, service)
        error = APIErrorEnvelope(
            error=APIError(
                message="The gateway is unavailable.",
                type="server_error",
                param=None,
                code="provider_unavailable",
            )
        )
        return JSONResponse(error.model_dump(), status_code=503)

    return application


app = create_app()
