"""Configuration for gateway authentication, providers and background services."""

from dataclasses import dataclass
from hmac import compare_digest
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, HttpUrl, RedisDsn, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

from .contracts import CosineSimilarity, Nonempty, PositiveInt, Tier, UnitScore
from .router_features import DEFAULT_ROUTER_ARTIFACT

type UpstreamName = Literal["primary", "fallback"]


@dataclass(frozen=True, slots=True)
class UpstreamSettings:
    name: UpstreamName
    base_url: str
    api_key: SecretStr
    models: dict[Tier, str]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ROUTELENS_",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        validate_by_name=True,
    )

    gateway_api_key: SecretStr | None = None
    gateway_api_keys: dict[str, SecretStr] = Field(default_factory=dict)
    primary_base_url: HttpUrl | None = None
    primary_api_key: SecretStr | None = None
    primary_tier_1_model: Nonempty | None = None
    primary_tier_2_model: Nonempty | None = None
    primary_tier_3_model: Nonempty | None = None
    fallback_base_url: HttpUrl | None = None
    fallback_api_key: SecretStr | None = None
    fallback_tier_1_model: Nonempty | None = None
    fallback_tier_2_model: Nonempty | None = None
    fallback_tier_3_model: Nonempty | None = None
    router_model_path: Path | None = DEFAULT_ROUTER_ARTIFACT
    pricing_file: Path | None = None

    redis_url: RedisDsn | None = None
    qdrant_url: HttpUrl | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: Nonempty = "routelens_cache"
    embedding_model_path: Path | None = None
    cache_similarity_threshold: CosineSimilarity = 0.95
    cache_ttl_seconds: PositiveInt = 3600
    cache_policy_revision: Nonempty = "1"

    shadow_enabled: bool = False
    shadow_sample_rate: UnitScore = 0.01
    shadow_stream: Nonempty = "routelens:shadow"
    shadow_consumer_group: Nonempty = "routelens-shadow-workers"
    shadow_provider: UpstreamName = "fallback"
    shadow_model: Nonempty | None = None
    judge_provider: UpstreamName = "primary"
    judge_model: Nonempty | None = None

    postgres_user: Annotated[str, Field(validation_alias="POSTGRES_USER")] = "routelens"
    postgres_password: Annotated[
        SecretStr | None, Field(validation_alias="POSTGRES_PASSWORD")
    ] = None
    postgres_db: Annotated[str, Field(validation_alias="POSTGRES_DB")] = "routelens"
    postgres_host: str = "127.0.0.1"
    postgres_port: Annotated[int, Field(gt=0, le=65535)] = 5432
    telemetry_capacity: Annotated[int, Field(gt=0)] = 1024

    request_timeout_ms: Annotated[int, Field(gt=0)] = 30_000
    first_chunk_timeout_ms: Annotated[int, Field(gt=0)] = 10_000
    stream_timeout_ms: Annotated[int, Field(gt=0)] = 120_000
    provider_connect_timeout_ms: Annotated[int, Field(gt=0)] = 2_000
    provider_response_timeout_ms: Annotated[int, Field(gt=0)] = 12_000
    provider_first_chunk_timeout_ms: Annotated[int, Field(gt=0)] = 8_000
    provider_stream_idle_timeout_ms: Annotated[int, Field(gt=0)] = 15_000
    router_timeout_ms: PositiveInt = 20
    cache_timeout_ms: PositiveInt = 75
    shadow_enqueue_timeout_ms: PositiveInt = 15
    shadow_job_timeout_ms: PositiveInt = 60_000
    breaker_failure_threshold: PositiveInt = 3
    breaker_cooldown_ms: PositiveInt = 30_000

    @model_validator(mode="after")
    def validate_configuration(self) -> Self:
        if self.gateway_api_key is not None and self.gateway_api_keys:
            raise ValueError("configure one gateway credential mode")
        credentials = self.tenant_credentials()
        keys = {key.get_secret_value() for key in credentials.values()}
        if any(not tenant.strip() for tenant in credentials) or any(
            not key or any(char.isspace() for char in key) for key in keys
        ):
            raise ValueError(
                "tenant IDs and gateway keys must be nonempty; keys cannot contain whitespace"
            )
        if len(keys) != len(credentials):
            raise ValueError("gateway credentials must be unique across tenants")

        upstreams = self.upstreams()
        if self.shadow_enabled:
            if self.redis_url is None or self.postgres_password is None:
                raise ValueError("shadow evaluation requires Redis and PostgreSQL")
            self.shadow_targets(upstreams)
        if self.first_chunk_timeout_ms > self.stream_timeout_ms:
            raise ValueError(
                "first chunk budget must fit within the total stream budget"
            )
        return self

    def upstreams(self) -> tuple[UpstreamSettings, ...]:
        primary = _upstream(
            "primary",
            self.primary_base_url,
            self.primary_api_key,
            self.primary_tier_1_model,
            self.primary_tier_2_model,
            self.primary_tier_3_model,
        )
        fallback = _upstream(
            "fallback",
            self.fallback_base_url,
            self.fallback_api_key,
            self.fallback_tier_1_model,
            self.fallback_tier_2_model,
            self.fallback_tier_3_model,
        )
        if (
            primary is not None
            and fallback is not None
            and primary.base_url == fallback.base_url
        ):
            raise ValueError(
                "primary and fallback must use distinct upstream base URLs"
            )
        return tuple(
            upstream for upstream in (primary, fallback) if upstream is not None
        )

    def shadow_targets(
        self, upstreams: tuple[UpstreamSettings, ...]
    ) -> tuple[tuple[UpstreamSettings, str], tuple[UpstreamSettings, str]]:
        providers = {upstream.name: upstream for upstream in upstreams}
        shadow, judge = (
            providers.get(self.shadow_provider),
            providers.get(self.judge_provider),
        )
        if (
            shadow is None
            or judge is None
            or not self.shadow_model
            or not self.judge_model
        ):
            raise ValueError(
                "configure the shadow and judge providers and models together"
            )
        return (shadow, self.shadow_model), (judge, self.judge_model)

    def tenant_credentials(self) -> dict[str, SecretStr]:
        if self.gateway_api_key is not None:
            return {"default": self.gateway_api_key}
        return self.gateway_api_keys

    def postgres_url(self) -> URL | None:
        if self.postgres_password is None:
            return None
        return URL.create(
            "postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


def _upstream(
    name: UpstreamName,
    base_url: HttpUrl | None,
    api_key: SecretStr | None,
    tier_1: str | None,
    tier_2: str | None,
    tier_3: str | None,
) -> UpstreamSettings | None:
    if all(value is None for value in (base_url, api_key, tier_1, tier_2, tier_3)):
        return None
    if (
        base_url is None
        or api_key is None
        or not api_key.get_secret_value()
        or not tier_3
    ):
        raise ValueError(
            f"configure the {name} base URL, API key and Tier 3 model together"
        )
    if any((base_url.username, base_url.password, base_url.query, base_url.fragment)):
        raise ValueError(
            f"{name} base URL cannot contain user info, a query or a fragment"
        )
    return UpstreamSettings(
        name=name,
        base_url=str(base_url).rstrip("/"),
        api_key=api_key,
        models={
            "tier_1": tier_1 or tier_3,
            "tier_2": tier_2 or tier_3,
            "tier_3": tier_3,
        },
    )


class TenantAuthenticator:
    def __init__(self, credentials: dict[str, SecretStr]) -> None:
        self._credentials = {
            tenant: key.get_secret_value().encode()
            for tenant, key in credentials.items()
        }

    def resolve(self, authorization: list[str]) -> str | None:
        if len(authorization) != 1:
            return None
        parts = authorization[0].split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        token = parts[1].encode()
        tenant_id = None
        for tenant, key in self._credentials.items():
            if compare_digest(token, key):
                tenant_id = tenant
        return tenant_id
