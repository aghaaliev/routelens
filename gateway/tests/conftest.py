import pytest
from pydantic import HttpUrl, SecretStr

from gateway.app.settings import Settings
from gateway.app.telemetry import RequestTelemetry
from gateway.tests.analytics_fixtures import (
    analytics_client as analytics_client,
)
from gateway.tests.analytics_fixtures import (
    analytics_database as analytics_database,
)
from gateway.tests.analytics_fixtures import (
    unseeded_analytics_database as unseeded_analytics_database,
)


class MemoryTelemetryStore:
    def __init__(self) -> None:
        self.records: list[RequestTelemetry] = []

    async def persist(self, record: RequestTelemetry) -> None:
        self.records.append(record)


@pytest.fixture
def gateway_settings() -> Settings:
    return Settings(
        _env_file=None,
        gateway_api_key=SecretStr("gateway-test-key"),
        gateway_api_keys={},
        primary_base_url=HttpUrl("https://provider.test/v1"),
        primary_api_key=SecretStr("provider-test-key"),
        primary_tier_3_model="model-a",
        router_model_path=None,
    )


@pytest.fixture
def telemetry_store() -> MemoryTelemetryStore:
    return MemoryTelemetryStore()
