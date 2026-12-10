import pytest
from pydantic import HttpUrl, SecretStr

from gateway.app.settings import Settings
from gateway.app.telemetry import RequestTelemetry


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
    )


@pytest.fixture
def telemetry_store() -> MemoryTelemetryStore:
    return MemoryTelemetryStore()
