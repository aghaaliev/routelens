from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
import respx
from conftest import MemoryTelemetryStore
from pydantic import ValidationError

from gateway.app import create_app
from gateway.app.contracts import APIErrorEnvelope, ChatCompletionResponse
from gateway.app.settings import Settings

CHAT_PATH = "/v1/chat/completions"
PROVIDER_URL = "https://provider.test/v1/chat/completions"
AUTH = {"Authorization": "Bearer gateway-test-key"}
USER = {"role": "user", "content": "What is the forecast for Baku?"}
REQUEST = {"model": "routelens-auto", "messages": [USER]}
TOOL_CALL = {
    "id": "call_forecast",
    "type": "function",
    "function": {"name": "forecast", "arguments": '{ "city": "Baku" }'},
}
TOOL = {
    "type": "function",
    "function": {
        "name": "forecast",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}
UPSTREAM = {
    "id": "chatcmpl-upstream",
    "created": 1,
    "object": "chat.completion",
    "model": "model-a",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Clear skies ☀",
                "refusal": None,
            },
            "finish_reason": "stop",
            "logprobs": None,
        }
    ],
}


@pytest_asyncio.fixture
async def chat_client(
    gateway_settings: Settings, telemetry_store: MemoryTelemetryStore
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(gateway_settings, telemetry_store=telemetry_store)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client


@pytest.mark.asyncio
async def test_text_completion_from_configured_provider(
    chat_client: httpx.AsyncClient,
) -> None:
    usage = {
        "prompt_tokens": 8,
        "completion_tokens": 4,
        "total_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 2, "audio_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 1, "audio_tokens": 0},
    }
    started = int(time.time())
    with respx.mock as upstream:
        route = upstream.post(PROVIDER_URL).respond(
            json={**UPSTREAM, "usage": usage, "system_fingerprint": "fp-provider"}
        )
        response = await chat_client.post(CHAT_PATH, json=REQUEST, headers=AUTH)

    assert route.call_count == 1
    provider_request = route.calls.last.request
    assert provider_request.headers["authorization"] == "Bearer provider-test-key"
    forwarded = json.loads(provider_request.content)
    assert forwarded["messages"] == REQUEST["messages"]
    assert forwarded["model"] == "model-a"
    assert not forwarded.get("stream", False)

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    completion = ChatCompletionResponse.model_validate_json(response.content)
    assert completion.id.startswith("chatcmpl-")
    assert completion.id != UPSTREAM["id"]
    assert started <= completion.created <= int(time.time())
    assert response.json() == {
        "id": completion.id,
        "object": "chat.completion",
        "created": completion.created,
        "model": "model-a",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Clear skies ☀"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 8,
            "completion_tokens": 4,
            "total_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 2},
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
        "system_fingerprint": "fp-provider",
    }


@pytest.mark.asyncio
async def test_tool_calls_and_results_round_trip(
    chat_client: httpx.AsyncClient,
) -> None:
    messages = [
        {"role": "system", "content": "Report the forecast."},
        {"role": "developer", "content": "Use the tool for current conditions."},
        USER,
    ]
    options = {
        "tools": [TOOL],
        "tool_choice": {"type": "function", "function": {"name": "forecast"}},
        "parallel_tool_calls": False,
        "n": 1,
        "temperature": 0.4,
        "top_p": 0.9,
        "frequency_penalty": 0.2,
        "presence_penalty": -0.2,
        "max_tokens": 64,
        "stop": ["END"],
        "seed": 42,
        "user": "customer-user",
        "response_format": {"type": "text"},
    }
    with respx.mock as upstream:
        route = upstream.post(PROVIDER_URL)
        route.side_effect = [
            httpx.Response(
                200,
                json={
                    **UPSTREAM,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "tool_calls": [TOOL_CALL]},
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            ),
            httpx.Response(200, json=UPSTREAM),
        ]
        tool_response = await chat_client.post(
            CHAT_PATH, headers=AUTH, json={**REQUEST, "messages": messages, **options}
        )
        assert tool_response.status_code == 200
        first = ChatCompletionResponse.model_validate_json(tool_response.content)
        assistant = tool_response.json()["choices"][0]["message"]
        assert assistant == {
            "role": "assistant",
            "content": None,
            "tool_calls": [TOOL_CALL],
        }
        assert first.choices[0].finish_reason == "tool_calls"
        assert "usage" not in tool_response.json()

        result = {
            "role": "tool",
            "content": "Clear skies ☀",
            "tool_call_id": TOOL_CALL["id"],
        }
        history = [*messages, assistant, result]
        text_response = await chat_client.post(
            CHAT_PATH,
            headers=AUTH,
            json={**REQUEST, "messages": history, "tools": [TOOL]},
        )

    assert text_response.status_code == 200
    followup = ChatCompletionResponse.model_validate_json(text_response.content)
    assert followup.choices[0].message.content == "Clear skies ☀"
    assert followup.id != first.id
    assert route.call_count == 2
    sent_first, sent_second = (json.loads(call.request.content) for call in route.calls)
    assert sent_first["model"] == "model-a"
    assert sent_first["messages"] == messages
    for option, value in options.items():
        if option != "max_tokens":
            assert sent_first[option] == value
    assert sent_first["max_completion_tokens"] == 64
    assert "max_tokens" not in sent_first
    assert sent_second["model"] == "model-a"
    assert sent_second["messages"] == history


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changes", "param"),
    [
        pytest.param(
            {"messages": [{"role": "moderator", "content": "x"}]},
            "messages.0.role",
            id="role",
        ),
        pytest.param(
            {"messages": [{"role": "user", "content": []}]},
            "messages.0.content",
            id="multimodal",
        ),
        pytest.param({"logprobs": True}, "logprobs", id="unsupported-field"),
        pytest.param({"functions": []}, "functions", id="legacy-functions"),
        pytest.param(
            {"response_format": {"type": "json_schema"}},
            "response_format.type",
            id="json-schema",
        ),
        pytest.param({"n": 2}, "n", id="multiple-choices"),
        pytest.param({"stream": "true"}, "stream", id="strict-bool"),
        pytest.param(
            {
                "messages": [
                    USER,
                    {"role": "tool", "content": "result", "tool_call_id": "orphan"},
                ]
            },
            None,
            id="orphan-result",
        ),
        pytest.param(
            {"messages": [USER, {"role": "assistant", "tool_calls": [TOOL_CALL]}]},
            None,
            id="missing-result",
        ),
        pytest.param(
            {
                "tools": [TOOL],
                "tool_choice": {"type": "function", "function": {"name": "undeclared"}},
            },
            None,
            id="undeclared-tool-choice",
        ),
    ],
)
async def test_invalid_request_is_rejected_before_upstream(
    chat_client: httpx.AsyncClient, changes: dict[str, object], param: str | None
) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        route = upstream.post(PROVIDER_URL).respond(json=UPSTREAM)
        response = await chat_client.post(
            CHAT_PATH, json={**REQUEST, **changes}, headers=AUTH
        )

    assert route.call_count == 0
    assert response.status_code == 400
    error = APIErrorEnvelope.model_validate_json(response.content).error
    assert error.code == "invalid_request"
    assert error.type == "invalid_request_error"
    assert error.param == param


@pytest.mark.asyncio
async def test_malformed_json_is_rejected_before_upstream(
    chat_client: httpx.AsyncClient,
) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        route = upstream.post(PROVIDER_URL).respond(json=UPSTREAM)
        response = await chat_client.post(
            CHAT_PATH,
            content=b'{"model":',
            headers={**AUTH, "Content-Type": "application/json"},
        )

    assert route.call_count == 0
    assert response.status_code == 400
    error = APIErrorEnvelope.model_validate_json(response.content).error
    assert error.code == "invalid_request"
    assert error.type == "invalid_request_error"


@pytest.mark.asyncio
async def test_unknown_model_is_rejected_before_upstream(
    chat_client: httpx.AsyncClient,
) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        route = upstream.post(PROVIDER_URL).respond(json=UPSTREAM)
        response = await chat_client.post(
            CHAT_PATH, json={**REQUEST, "model": "model-a"}, headers=AUTH
        )

    assert route.call_count == 0
    assert response.status_code == 404
    error = APIErrorEnvelope.model_validate_json(response.content).error
    assert error.code == "model_not_found"
    assert error.type == "invalid_request_error"
    assert error.param == "model"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "authorization", [None, "Basic gateway-test-key", "Bearer unknown"]
)
async def test_invalid_gateway_credentials_are_rejected_before_upstream(
    chat_client: httpx.AsyncClient, authorization: str | None
) -> None:
    headers = {} if authorization is None else {"Authorization": authorization}
    with respx.mock(assert_all_called=False) as upstream:
        route = upstream.post(PROVIDER_URL).respond(json=UPSTREAM)
        response = await chat_client.post(CHAT_PATH, headers=headers, json=REQUEST)

    assert route.call_count == 0
    assert response.status_code == 401
    error = APIErrorEnvelope.model_validate_json(response.content).error
    assert error.code == "invalid_api_key"
    assert error.type == "authentication_error"
    assert error.param is None


@pytest.mark.asyncio
async def test_tenant_credentials_load_from_environment(
    monkeypatch: pytest.MonkeyPatch,
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
) -> None:
    monkeypatch.delenv("ROUTELENS_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv(
        "ROUTELENS_GATEWAY_API_KEYS", '{"north":"key-north","south":"key-south"}'
    )
    settings = Settings(
        _env_file=None,
        primary_base_url=gateway_settings.primary_base_url,
        primary_api_key=gateway_settings.primary_api_key,
        primary_tier_3_model=gateway_settings.primary_tier_3_model,
    )
    app = create_app(settings, telemetry_store=telemetry_store)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            with respx.mock as upstream:
                route = upstream.post(PROVIDER_URL).respond(json=UPSTREAM)
                response = await client.post(
                    CHAT_PATH,
                    headers={"Authorization": "Bearer key-south"},
                    json={**REQUEST, "user": "north"},
                )

    assert response.status_code == 200
    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["user"] == "north"
    assert [record.tenant_id for record in telemetry_store.records] == ["south"]


@pytest.mark.parametrize(
    ("single_key", "tenant_keys"),
    [
        pytest.param("single", '{"one":"mapped"}', id="mixed-modes"),
        pytest.param("", '{"one":"shared","two":"shared"}', id="duplicate-credentials"),
        pytest.param("", '{"one":""}', id="empty-credential"),
    ],
)
def test_invalid_tenant_credential_configuration(
    monkeypatch: pytest.MonkeyPatch, single_key: str, tenant_keys: str
) -> None:
    if single_key:
        monkeypatch.setenv("ROUTELENS_GATEWAY_API_KEY", single_key)
    else:
        monkeypatch.delenv("ROUTELENS_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv("ROUTELENS_GATEWAY_API_KEYS", tenant_keys)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_status", "status", "code"),
    [
        (400, 400, "provider_rejected_request"),
        (404, 400, "provider_rejected_request"),
        (422, 400, "provider_rejected_request"),
        (401, 502, "provider_error"),
        (403, 502, "provider_error"),
        (408, 504, "provider_timeout"),
        (429, 503, "provider_unavailable"),
        (500, 503, "provider_unavailable"),
    ],
)
async def test_upstream_error_statuses_are_sanitized(
    chat_client: httpx.AsyncClient, upstream_status: int, status: int, code: str
) -> None:
    sensitive = "unexpected provider credential in response"
    with respx.mock as upstream:
        route = upstream.post(PROVIDER_URL).respond(upstream_status, text=sensitive)
        response = await chat_client.post(CHAT_PATH, json=REQUEST, headers=AUTH)

    assert route.call_count == 1
    assert response.status_code == status
    error = APIErrorEnvelope.model_validate_json(response.content).error
    assert error.code == code
    assert error.type == ("invalid_request_error" if status == 400 else "server_error")
    assert error.param is None
    assert sensitive not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream_body",
    [
        pytest.param(b'{"included-secret":', id="malformed-json"),
        pytest.param(
            json.dumps({**UPSTREAM, "choices": []}).encode(), id="missing-choice"
        ),
        pytest.param(
            json.dumps(
                {
                    **UPSTREAM,
                    "usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 4,
                        "total_tokens": 0,
                    },
                }
            ).encode(),
            id="invalid-usage",
        ),
    ],
)
async def test_malformed_upstream_success_is_a_protocol_error(
    chat_client: httpx.AsyncClient, upstream_body: bytes
) -> None:
    with respx.mock as upstream:
        route = upstream.post(PROVIDER_URL).respond(
            content=upstream_body, headers={"Content-Type": "application/json"}
        )
        response = await chat_client.post(CHAT_PATH, json=REQUEST, headers=AUTH)

    assert route.call_count == 1
    assert response.status_code == 502
    error = APIErrorEnvelope.model_validate_json(response.content).error
    assert error.code == "provider_error"
    assert error.type == "server_error"
    assert error.param is None
    assert "included-secret" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (httpx.ConnectError("provider transport details"), 502, "provider_error"),
        (httpx.ReadTimeout("provider transport details"), 504, "provider_timeout"),
    ],
)
async def test_provider_transport_failures_are_sanitized(
    chat_client: httpx.AsyncClient, failure: httpx.RequestError, status: int, code: str
) -> None:
    with respx.mock as upstream:
        route = upstream.post(PROVIDER_URL)
        route.side_effect = failure
        response = await chat_client.post(CHAT_PATH, json=REQUEST, headers=AUTH)

    assert route.call_count == 1
    assert response.status_code == status
    error = APIErrorEnvelope.model_validate_json(response.content).error
    assert error.code == code
    assert error.type == "server_error"
    assert error.param is None
    assert "provider transport details" not in response.text
