"""Configuration for gateway authentication, the upstream and telemetry."""

from hmac import compare_digest
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, HttpUrl, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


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
    primary_tier_3_model: str | None = None
    pricing_file: Path | None = None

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

        upstream = (
            self.primary_base_url,
            self.primary_api_key,
            self.primary_tier_3_model,
        )
        if any(value is not None for value in upstream) and not all(upstream):
            raise ValueError(
                "configure the primary base URL, API key and model together"
            )
        if self.primary_base_url is not None and any(
            (
                self.primary_base_url.username,
                self.primary_base_url.password,
                self.primary_base_url.query,
                self.primary_base_url.fragment,
            )
        ):
            raise ValueError(
                "primary base URL cannot contain user info, a query or a fragment"
            )
        if self.first_chunk_timeout_ms > self.stream_timeout_ms:
            raise ValueError(
                "first chunk budget must fit within the total stream budget"
            )
        return self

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
