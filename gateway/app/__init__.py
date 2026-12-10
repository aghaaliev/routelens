"""RouteLens ASGI entry point."""

from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from time import monotonic

import httpx
from fastapi import FastAPI, Request
from starlette.responses import JSONResponse, Response

from .chat import ChatResponse, ChatService
from .contracts import APIError, APIErrorEnvelope
from .pricing import PricingTable
from .provider import OpenAIProvider
from .settings import Settings, TenantAuthenticator
from .telemetry import PostgresTelemetryStore, TelemetryHandoff, TelemetryStore


def create_app(
    settings: Settings | None = None,
    *,
    telemetry_store: TelemetryStore | None = None,
    clock: Callable[[], float] = monotonic,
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
            provider = None
            if (
                config.primary_base_url is not None
                and config.primary_api_key is not None
                and config.primary_tier_3_model is not None
            ):
                connect = config.provider_connect_timeout_ms / 1000
                client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        timeout=httpx.Timeout(None, connect=connect, pool=connect),
                    )
                )
                provider = OpenAIProvider(
                    client,
                    name="primary",
                    model=config.primary_tier_3_model,
                    base_url=str(config.primary_base_url),
                    api_key=config.primary_api_key.get_secret_value(),
                )

            handoff = TelemetryHandoff(config.telemetry_capacity, store)
            await handoff.start()
            stack.push_async_callback(handoff.close)
            application.state.telemetry = handoff
            application.state.chat_service = ChatService(
                settings=config,
                authenticator=TenantAuthenticator(config.tenant_credentials()),
                provider=provider,
                telemetry=handoff,
                pricing=pricing,
                clock=clock,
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
