"""RouteLens ASGI entry point."""

from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from hashlib import sha256
from json import dumps
from time import monotonic

import httpx
from fastapi import FastAPI, Request
from starlette.responses import JSONResponse, Response

from .cache import CompletionCache
from .chat import ChatResponse, ChatService, ProviderCandidate
from .circuit_breaker import CircuitBreaker
from .contracts import APIError, APIErrorEnvelope, BreakerSettings
from .embedding import OnnxEmbedder
from .pricing import PricingTable
from .provider import OpenAIProvider
from .router import ComplexityRouter
from .settings import Settings, TenantAuthenticator, UpstreamSettings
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


def create_app(
    settings: Settings | None = None,
    *,
    telemetry_store: TelemetryStore | None = None,
    clock: Callable[[], float] = monotonic,
    cache: CompletionCache | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        config = settings if settings is not None else Settings()
        async with AsyncExitStack() as stack:
            store = telemetry_store
            if store is None and (url := config.postgres_url()) is not None:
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
            application.state.telemetry = handoff
            application.state.chat_service = ChatService(
                settings=config,
                authenticator=TenantAuthenticator(config.tenant_credentials()),
                candidates=tuple(candidates),
                router=router,
                telemetry=handoff,
                pricing=pricing,
                clock=clock,
                cache=completion_cache,
            )
            try:
                yield
            finally:
                application.state.chat_service = None

    application = FastAPI(title="RouteLens", lifespan=lifespan)
    application.state.chat_service = None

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
