# RouteLens architecture and contracts

RouteLens serves `POST /v1/chat/completions`. The gateway generates a request ID at admission and resolves the tenant from `Authorization: Bearer <gateway-key>`. For single-tenant use, `ROUTELENS_GATEWAY_API_KEY` maps to the `default` tenant. `ROUTELENS_GATEWAY_API_KEYS` is a JSON object mapping tenant IDs to unique credentials. Configure exactly one credential mode for the authenticated endpoint. Load credentials through `pydantic-settings`. `routelens-auto` is the public model alias. The response identifies the concrete model that served the request. [Milestones and acceptance tests](ROADMAP.md)

## Pydantic v2 contracts

The Python 3.12 declarations below form one module in the order shown. Models forbid unknown fields and nonfinite numbers and use strict validation. A field without a default must be present even when its type permits `null`. Pydantic validates API payloads in JSON mode, where a decimal can be represented as a string. Additional sequencing rules span messages, upstream events or requests and apply at the gateway boundary.

### ChatCompletion request

The endpoint accepts text messages and modern function tools with one choice. Images, audio, multimodal content arrays, legacy `functions` and `function_call`, log probabilities, JSON Schema response mode, provider-specific options and additional choices are outside this compatibility profile. Function parameter schemas are JSON objects. Function arguments are opaque JSON strings on the wire, and the gateway leaves tool execution to the client.

```python
from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


Nonempty = Annotated[str, Field(min_length=1)]
PositiveInt = Annotated[int, Field(gt=0)]
NonnegativeInt = Annotated[int, Field(ge=0)]
Milliseconds = Annotated[float, Field(ge=0)]
UnitScore = Annotated[float, Field(ge=0, le=1)]
CosineSimilarity = Annotated[float, Field(ge=-1, le=1)]
Temperature = Annotated[float, Field(ge=0, le=2)]
Penalty = Annotated[float, Field(ge=-2, le=2)]
ToolName = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
ChoiceIndex = Annotated[int, Field(ge=0, le=0)]
OneChoice = Annotated[int, Field(ge=1, le=1)]
JudgeScore = Annotated[int, Field(ge=0, le=10)]
USDDelta = Annotated[Decimal, Field(max_digits=18, decimal_places=8)]
type JSONValue = dict[str, JSONValue] | list[JSONValue] | str | bool | int | float | None


class TextMessage(Contract):
    role: Literal["system", "developer", "user"]
    content: str
    name: Nonempty | None = None


class FunctionCall(Contract):
    name: ToolName
    arguments: str


class FunctionToolCall(Contract):
    id: Nonempty
    type: Literal["function"]
    function: FunctionCall


class AssistantMessage(Contract):
    role: Literal["assistant"]
    name: Nonempty | None = None
    content: str | None = None
    refusal: str | None = None
    tool_calls: Annotated[list[FunctionToolCall], Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def validate_payload(self) -> Self:
        if self.content is None and self.refusal is None and self.tool_calls is None:
            raise ValueError("assistant message requires content, refusal or tool calls")
        if self.tool_calls:
            ids = {call.id for call in self.tool_calls}
            if len(ids) != len(self.tool_calls):
                raise ValueError("tool call IDs must be unique within the message")
        return self


class ToolMessage(Contract):
    role: Literal["tool"]
    content: str
    tool_call_id: Nonempty


ChatMessage = Annotated[
    TextMessage | AssistantMessage | ToolMessage, Field(discriminator="role")
]


class FunctionDefinition(Contract):
    name: ToolName
    description: str | None = None
    parameters: dict[str, JSONValue] | None = None
    strict: bool | None = None


class FunctionTool(Contract):
    type: Literal["function"]
    function: FunctionDefinition


class FunctionReference(Contract):
    name: ToolName


class NamedToolChoice(Contract):
    type: Literal["function"]
    function: FunctionReference


class ResponseFormat(Contract):
    type: Literal["text", "json_object"]


class StreamOptions(Contract):
    include_usage: bool = False


class ChatCompletionRequest(Contract):
    model: Nonempty
    messages: Annotated[list[ChatMessage], Field(min_length=1)]
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: OneChoice = 1
    temperature: Temperature | None = None
    top_p: UnitScore | None = None
    frequency_penalty: Penalty | None = None
    presence_penalty: Penalty | None = None
    max_completion_tokens: PositiveInt | None = None
    max_tokens: PositiveInt | None = None
    stop: Nonempty | Annotated[list[Nonempty], Field(min_length=1, max_length=4)] | None = None
    seed: int | None = None
    user: Nonempty | None = None
    response_format: ResponseFormat | None = None
    tools: Annotated[list[FunctionTool], Field(min_length=1, max_length=128)] | None = None
    tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None = None
    parallel_tool_calls: bool | None = None

    @model_validator(mode="after")
    def validate_options(self) -> Self:
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options requires stream=true")
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("supply only one token limit")
        if self.tools is None:
            if self.tool_choice not in (None, "none") or self.parallel_tool_calls is not None:
                raise ValueError("tool options require tools")
        else:
            names = {tool.function.name for tool in self.tools}
            if len(names) != len(self.tools):
                raise ValueError("tool names must be unique")
            if isinstance(self.tool_choice, NamedToolChoice):
                if self.tool_choice.function.name not in names:
                    raise ValueError("tool_choice must refer to a declared tool")
        return self

    @model_validator(mode="after")
    def validate_tool_history(self) -> Self:
        pending: set[str] = set()
        for message in self.messages:
            if isinstance(message, ToolMessage):
                if message.tool_call_id not in pending:
                    raise ValueError("tool result must refer to a pending call")
                pending.remove(message.tool_call_id)
                continue
            if pending:
                raise ValueError("all tool calls require results before the next message")
            if isinstance(message, AssistantMessage) and message.tool_calls:
                pending = {call.id for call in message.tool_calls}
        if pending:
            raise ValueError("all tool calls in request history require results")
        return self
```

Forward supported options that the client supplies and preserve message order. Normalize `max_tokens` to `max_completion_tokens` internally. Provider adapters translate it when needed. `user` is client metadata. Tenant identity comes from the gateway credential. An unrecognized model alias returns HTTP 404 with `model_not_found`.

### ChatCompletion response and SSE chunk

```python
FinishReason = Literal["stop", "length", "tool_calls", "content_filter"]


class PromptTokensDetails(Contract):
    cached_tokens: NonnegativeInt | None = None


class CompletionTokensDetails(Contract):
    reasoning_tokens: NonnegativeInt | None = None


class CompletionUsage(Contract):
    prompt_tokens: NonnegativeInt
    completion_tokens: NonnegativeInt
    total_tokens: NonnegativeInt
    prompt_tokens_details: PromptTokensDetails | None = None
    completion_tokens_details: CompletionTokensDetails | None = None

    @model_validator(mode="after")
    def validate_total(self) -> Self:
        if self.total_tokens != self.prompt_tokens + self.completion_tokens:
            raise ValueError("total_tokens must equal prompt_tokens + completion_tokens")
        return self


class ChatCompletionChoice(Contract):
    index: ChoiceIndex
    message: AssistantMessage
    finish_reason: FinishReason

    @model_validator(mode="after")
    def validate_finish(self) -> Self:
        if self.finish_reason == "tool_calls" and not self.message.tool_calls:
            raise ValueError("tool_calls finish requires a tool call")
        return self


class ChatCompletionResponse(Contract):
    id: Annotated[str, Field(pattern=r"^chatcmpl-.+$")]
    object: Literal["chat.completion"]
    created: NonnegativeInt
    model: Nonempty
    choices: Annotated[list[ChatCompletionChoice], Field(min_length=1, max_length=1)]
    usage: CompletionUsage | None = None
    system_fingerprint: Nonempty | None = None


class FunctionCallDelta(Contract):
    name: str | None = None
    arguments: str | None = None

    @model_validator(mode="after")
    def validate_fragment(self) -> Self:
        if self.name is None and self.arguments is None:
            raise ValueError("function delta requires a name or arguments fragment")
        return self


class ToolCallDelta(Contract):
    index: NonnegativeInt
    id: Nonempty | None = None
    type: Literal["function"] | None = None
    function: FunctionCallDelta | None = None

    @model_validator(mode="after")
    def validate_fragment(self) -> Self:
        if (self.id is None) != (self.type is None):
            raise ValueError("tool call ID and type must occur together")
        if self.id is None and self.function is None:
            raise ValueError("tool call delta requires an ID or a function fragment")
        return self


class ChatDelta(Contract):
    role: Literal["assistant"] | None = None
    content: str | None = None
    refusal: str | None = None
    tool_calls: Annotated[list[ToolCallDelta], Field(min_length=1)] | None = None


class ChatChunkChoice(Contract):
    index: ChoiceIndex
    delta: ChatDelta
    finish_reason: FinishReason | None

    @model_validator(mode="after")
    def validate_delta(self) -> Self:
        has_delta = bool(self.delta.model_dump(exclude_none=True))
        if has_delta == (self.finish_reason is not None):
            raise ValueError("choice requires either a delta or a finish reason")
        return self


class ChatCompletionChunk(Contract):
    id: Annotated[str, Field(pattern=r"^chatcmpl-.+$")]
    object: Literal["chat.completion.chunk"]
    created: NonnegativeInt
    model: Nonempty
    choices: Annotated[list[ChatChunkChoice], Field(max_length=1)]
    usage: CompletionUsage | None = None
    system_fingerprint: Nonempty | None = None

    @model_validator(mode="after")
    def validate_usage_frame(self) -> Self:
        if bool(self.choices) == (self.usage is not None):
            raise ValueError("a chunk requires either a choice or aggregate usage")
        return self


ErrorCode = Literal[
    "invalid_request", "invalid_api_key", "model_not_found", "provider_rejected_request",
    "provider_error", "provider_unavailable", "provider_timeout", "gateway_overloaded",
]


class APIError(Contract):
    message: Nonempty
    type: Literal["invalid_request_error", "authentication_error", "server_error"]
    param: str | None
    code: ErrorCode


class APIErrorEnvelope(Contract):
    error: APIError
```

- A successful non-stream request returns HTTP 200 and `application/json`. The response has a gateway-generated completion ID and Unix creation time in whole seconds. The assistant message always serializes `content`, including `null` for a tools-only response. Omit absent optional fields. Provider-reported usage and normalized token detail counts are optional.
- A successful stream returns HTTP 200 with `Content-Type: text/event-stream` and `Cache-Control: no-cache`. Frames are UTF-8 and use `data: <payload>\n\n`. Hold at most the first normalized choice frame before committing the HTTP headers. This allows fallback to finish before a client receives a success status. The first frame carries `delta.role = "assistant"`. All frames share the same response ID, creation time in whole seconds and concrete model.
- Emit subsequent deltas in provider order through an async generator tee. Tool-call indexes remain stable and start at zero. The first fragment for each index sets `id` and `type`, and later fragments omit those fields. Concatenate streamed function name and argument fragments separately in arrival order. Ordinary deltas carry `finish_reason: null`. The single finish frame carries `delta: {}` and a non-null `finish_reason`. Split any upstream frame that combines final output and a finish reason into two consecutive downstream frames.
- When `stream_options.include_usage` is true, choice frames carry `usage: null`. If the adapter has final usage, emit one additional chunk with `choices: []` and populated `usage` after the finish frame. With usage disabled, omit the `usage` key and usage-only chunk. Omit other unset optional chunk fields. A successful stream ends with exactly one `data: [DONE]\n\n`, separate from the JSON chunk model.
- Before HTTP headers are committed, errors return an `APIErrorEnvelope` JSON response with the appropriate status. After commitment, an upstream error or timeout emits one `data:` frame containing that envelope and closes the stream without a `[DONE]` marker. A client disconnect cancels upstream work and closes silently. A failed stream never switches providers or writes a completion to the cache.

For a successful non-stream request, a provider that reports usage can yield the following JSON response.

```json
{
  "id": "chatcmpl-example",
  "object": "chat.completion",
  "created": 1730000000,
  "model": "provider-model",
  "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}
  ],
  "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}
}
```

A minimal streaming exchange, abbreviated to show the wire framing.

```http
POST /v1/chat/completions HTTP/1.1
Content-Type: application/json
Authorization: Bearer <gateway-key>

{"model":"routelens-auto","messages":[{"role":"user","content":"Say hello"}],"stream":true}
```

```text
data: {"id":"chatcmpl-example","object":"chat.completion.chunk","created":1730000000,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-example","object":"chat.completion.chunk","created":1730000000,"model":"provider-model","choices":[{"index":0,"delta":{"content":"Hello!"},"finish_reason":null}]}

data: {"id":"chatcmpl-example","object":"chat.completion.chunk","created":1730000000,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]

```

### Routing, caching and shadow evaluation

```python
Tier = Literal["tier_1", "tier_2", "tier_3"]
RoutingReason = Literal["onnx_score", "router_timeout", "router_unavailable"]
JudgeWinner = Literal["primary", "shadow", "tie"]


class RoutingDecision(Contract):
    complexity_score: UnitScore
    selected_tier: Tier
    reason: RoutingReason
    router_latency_ms: Milliseconds

    @model_validator(mode="after")
    def validate_tier(self) -> Self:
        if self.reason != "onnx_score" and self.complexity_score != 1:
            raise ValueError("router degradation requires complexity_score=1")
        expected: Tier = "tier_1"
        if self.complexity_score >= 0.67:
            expected = "tier_3"
        elif self.complexity_score >= 0.33:
            expected = "tier_2"
        if self.selected_tier != expected:
            raise ValueError("selected_tier must match the complexity score")
        return self


class CacheResult(Contract):
    hit: bool
    similarity: CosineSimilarity | None
    guard_passed: bool
    cached_response: ChatCompletionResponse | None

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.guard_passed and self.similarity is None:
            raise ValueError("a passed guard requires a candidate")
        if self.hit != (self.cached_response is not None):
            raise ValueError("only a hit may carry a cached response")
        if self.hit and not self.guard_passed:
            raise ValueError("a hit requires a passed guard")
        return self


class ShadowEvalRecord(Contract):
    primary_model: Nonempty
    shadow_model: Nonempty
    swapped_order: bool
    judge_winner: JudgeWinner
    score_primary: JudgeScore
    score_shadow: JudgeScore
    judge_rationale: Nonempty
    cost_delta_usd: USDDelta

    @model_validator(mode="after")
    def validate_winner(self) -> Self:
        winner: JudgeWinner = "tie"
        if self.score_primary > self.score_shadow:
            winner = "primary"
        elif self.score_shadow > self.score_primary:
            winner = "shadow"
        if self.judge_winner != winner:
            raise ValueError("judge_winner must match the model scores")
        return self
```

**Router.** A bounded worker pool evaluates the bundled trained router with ONNX Runtime's CPU execution provider off the event loop. `ROUTELENS_ROUTER_MODEL_PATH` can override the packaged artifact. Complexity scores in `[0, 0.33)`, `[0.33, 0.67)` and `[0.67, 1]` select tiers 1, 2 and 3 respectively. An absent artifact, full queue, invalid score or inference error yields `router_unavailable`. A latency cap breach yields `router_timeout`. Either degradation selects tier 3 with effective score 1 so invalid or delayed inference uses the highest capability tier. The reason distinguishes that policy decision from an ONNX score. Router latency uses the monotonic clock from dispatch through score or fallback selection. Provider failover preserves the selected tier and uses each provider's configured concrete model for it.

Set the artifact's ONNX `model_version` to a positive integer. The session accepts a float32 input named `features` of shape `[N, width]` and reads a float32 or float64 output named `complexity_score` of shape `[N]`. The batch dimension can be static at one or dynamic. The gateway supplies one row per evaluation.

The bundled model declares `text_ngrams_v1` in the `routelens.text_features` ONNX metadata property. The metadata contains the ordered feature layout and train-fitted vocabulary. Its first eight columns encode the latest user message's character and word counts, line breaks, sentence punctuation, digits, code punctuation, separators, and distinct-word fraction. The remaining columns indicate the presence of vocabulary terms drawn from word unigrams and bigrams and within-word character trigrams. For text beyond 4,096 Unicode code points, preprocessing keeps the opening and closing portions. Requests without a user turn yield `router_unavailable` under this contract. The model computes the probability-weighted mean of tier anchors `0`, `0.5` and `1`, then bounds the score within the predicted tier's interval. The artifact digest includes the embedded feature metadata and participates in the cache policy revision.

Custom artifacts without the `routelens.text_features` property use `width = 8` and the following columns.

1. Number of messages.
2. Number of user turns.
3. Total length of message content.
4. Length of the last user turn's content, or zero without a user turn.
5. Number of declared tools.
6. Number of tool calls in message history.
7. Total length of tool-call arguments in message history.
8. Requested completion token limit, or zero if omitted.

Lengths count Unicode code points. The model supplies the normalization and scoring for these features.

An upstream must configure its Tier 3 model. Unset Tier 1 and Tier 2 model settings inherit that upstream's Tier 3 model.

**Cache.** The cache runs before routing. Eligible requests are non-streaming plain text with one user turn following optional system or developer messages, an explicit `temperature: 0`, absent or `1` for `top_p`, and no tool configuration or history. The exact cache in Redis uses a canonical request fingerprint scoped by tenant, the optional `user` value and serving policy revision. Semantic lookup uses ONNX embeddings from `ROUTELENS_EMBEDDING_MODEL_PATH` computed off the event loop and cosine search in Qdrant. Filter candidates by tenant, `user` value, policy revision, embedding revision, ordered policy messages, alias, and equal generation settings before applying the similarity cutoff. Use `ROUTELENS_CACHE_SIMILARITY_THRESHOLD` (default `0.95`, inclusive). Inspect in descending similarity, with cache entry ID ascending as the tie-breaker. Reuse the first candidate with a live payload and equal normalized entity and numeric values in the user text. Guard uncertainty is a miss. Only completed responses with `finish_reason="stop"` and text content eligible for reuse are stored, with `ROUTELENS_CACHE_TTL_SECONDS` defaulting to 3600. The configured `ROUTELENS_QDRANT_COLLECTION` holds vector indexes and references to expiring cache payloads.

On a hit, `CacheResult` describes the served candidate. On a miss, it describes the highest-ranked candidate inspected, if any. `similarity` is 1.0 for an exact candidate, the raw cosine similarity for an observed semantic candidate, or `null` when no candidate was inspected. `guard_passed` is true when that candidate passed the guard, which includes exact text equality. A disappeared or invalid cached payload can leave a passed guard with a miss. Cache failure, timeout or uncertainty proceeds to routing. A hit skips routing and provider I/O, generates a fresh response ID and creation time, preserves the served model and choice, and omits API usage. Request telemetry reports zero provider tokens and cost for a hit.

The guard recognizes a limited set of English request phrases and compares protected text in Unicode NFC. It preserves entity spelling and order, numbers, units and identifier punctuation. Other paraphrases can miss. Cache writes are best effort after the successful response is sent, with a separate 500 ms cap clipped to the remaining request deadline.

**Embedding artifact.** Use a self-contained ONNX model that runs on the CPU execution provider. Its single input is a string tensor named `text` of shape `[N]`. Its single output is a float32 or float64 tensor named `embedding` of shape `[N, D]`, where `D` is a fixed positive vector dimension. `N` can be dynamic or set to one. The gateway supplies the original user text and the model contains its text preprocessing. The gateway normalizes finite, nonzero vectors before cosine search. The artifact contents identify the embedding revision. Select a new `ROUTELENS_QDRANT_COLLECTION` when changing vector dimensions.

**Shadow evaluation.** `ROUTELENS_SHADOW_ENABLED` defaults to `false`. When enabled, sample at `ROUTELENS_SHADOW_SAMPLE_RATE` (default 0.01). Eligible output is a successful provider-served text completion with `finish_reason="stop"` and no refusal or tool calls. Its served provider and model pair must differ from the configured shadow pair. A supervised background coroutine submits the immutable job to the configured Redis Stream under its own enqueue deadline. The handler and SSE generator yield without awaiting the enqueue, a second completion or the judge. The tee retains at most 64 KiB of UTF-8 assistant text for shadow evaluation. Skip jobs exceeding the same output size limit for either HTTP response mode. A worker consumes jobs by request ID, invokes the configured shadow model, randomizes whether the primary answer appears first, and gives the judge two unlabelled answers in displayed order. Map the structured judge output back to model roles before validating and idempotently persisting the record in Postgres. `swapped_order=true` means the shadow answer was displayed first. The scores are integers from 0 to 10. The winner follows their comparison, and equal scores are a tie. `cost_delta_usd` is signed shadow completion cost minus the cost of the attempt that served the primary answer, including each answer's prompt and output charges. Earlier failed attempts and judge charges are accounted separately. Persist and serialize as a decimal string with at most eight fractional digits. Skip invalid or incomplete evaluations and ones without the pricing or usage for either answer.

## Provider resilience and latency

### Circuit breaker

Each gateway worker owns its own breaker per configured upstream provider, shared across that provider's tier models. Keep breaker admission and outcome updates atomic within the worker and release the lock before provider I/O. Use a monotonic clock and a generation on admitted attempts so completions from an earlier generation cannot change a newer state. The snapshot is internal to a worker. `retry_at_ms` uses that worker's monotonic clock, and a `HALF_OPEN` state denotes an active probe lease.

```python
BreakerState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class BreakerSettings(Contract):
    failure_threshold: PositiveInt = 3
    cooldown_ms: PositiveInt = 30_000


class BreakerSnapshot(Contract):
    state: BreakerState = "CLOSED"
    consecutive_failures: NonnegativeInt = 0
    retry_at_ms: Milliseconds | None = None
    generation: NonnegativeInt = 0

    @model_validator(mode="after")
    def validate_retry(self) -> Self:
        if (self.state == "OPEN") != (self.retry_at_ms is not None):
            raise ValueError("only an open breaker has a retry deadline")
        return self
```

| State | Event | Transition and action |
| --- | --- | --- |
| `CLOSED` | Admission | Permit the attempt. |
| `CLOSED` | Success | Reset the failure streak. A stream succeeds after its valid terminal frame. |
| `CLOSED` | Qualifying failure | Increment the streak in completion order. At the configured threshold, enter `OPEN`, set `retry_at_ms = now_ms + cooldown_ms`, and advance the generation. |
| `CLOSED` | Neutral outcome | Leave the streak unchanged. |
| `OPEN` | `now_ms < retry_at_ms` | Skip this provider. |
| `OPEN` | First eligible admission at or after `retry_at_ms` | Atomically enter `HALF_OPEN`, clear `retry_at_ms` and give the request the sole probe lease in the current generation. |
| `HALF_OPEN` | Competing admission | Skip this provider while the probe is in flight. |
| `HALF_OPEN` | Probe succeeds | Enter `CLOSED`, reset the streak and advance the generation. |
| `HALF_OPEN` | Probe fails or completes with a neutral outcome | Release the lease, reopen for a full cooldown and advance the generation. |

The threshold defaults to 3 qualifying failures (`ROUTELENS_BREAKER_FAILURE_THRESHOLD`). The cooldown defaults to 30,000 ms (`ROUTELENS_BREAKER_COOLDOWN_MS`). Qualifying failures are provider transport failures, provider phase timeouts, HTTP 408/429/5xx, or malformed or prematurely terminated upstream success responses. Other provider 4xx, client disconnects and clipping by the gateway deadline alone are neutral. A budget expiry clipped solely by a gateway deadline counts as API timeout without penalizing provider health.

Consider the same tier's primary and fallback in order, with at most one attempt per provider and two total. Skip a configured provider that is open or has a probe in flight. Admit an attempt only while positive applicable time remains. Fall back on a skipped primary or a qualifying pre-commit failure while budget remains. A validated complete JSON completion or downstream SSE header commitment ends fallback eligibility. Provider 4xx outside the qualifying set take the ordinary error path. An upstream credential error is a sanitized gateway error.

| Outcome before commitment | HTTP status | `error.code` |
| --- | --- | --- |
| Invalid payload or unsupported option | 400 | `invalid_request` |
| Missing or invalid gateway credential | 401 | `invalid_api_key` |
| Unknown public model alias | 404 | `model_not_found` |
| Upstream rejects an otherwise valid request with 400, 404 or 422 | 400 | `provider_rejected_request` |
| Upstream transport/protocol or other non-retryable upstream error | 502 | `provider_error` |
| All candidates skipped, or last admitted attempt ends with 429 or 5xx | 503 | `provider_unavailable` |
| Telemetry admission capacity is exhausted | 503 | `gateway_overloaded` |
| Gateway or last admitted provider attempt times out (including upstream 408) | 504 | `provider_timeout` |

Gateway expiry takes precedence over attempt errors. Otherwise selection follows the last admitted attempt. `error.param` holds a dotted field path when known and `null` otherwise. Codes 400/404 use `invalid_request_error`, 401 uses `authentication_error`, and 5xx uses `server_error`. Messages omit upstream credentials, bodies and internal details.

### Timeout budgets

All budgets are milliseconds. Measure absolute request deadlines from handler admission. Apply the minimum of a local phase deadline and the remaining applicable request or worker deadline. Each attempt has its own phase clocks while sharing the request deadline. Retries, fallback and stream frames never reset the absolute deadline.

```python
class TimeoutBudgets(Contract):
    request_timeout_ms: PositiveInt = 30_000
    first_chunk_timeout_ms: PositiveInt = 10_000
    stream_timeout_ms: PositiveInt = 120_000
    provider_connect_timeout_ms: PositiveInt = 2_000
    provider_response_timeout_ms: PositiveInt = 12_000
    provider_first_chunk_timeout_ms: PositiveInt = 8_000
    provider_stream_idle_timeout_ms: PositiveInt = 15_000
    router_timeout_ms: PositiveInt = 20
    cache_timeout_ms: PositiveInt = 75
    shadow_enqueue_timeout_ms: PositiveInt = 15
    shadow_job_timeout_ms: PositiveInt = 60_000

    @model_validator(mode="after")
    def validate_stream_first_chunk_budget(self) -> Self:
        if self.first_chunk_timeout_ms > self.stream_timeout_ms:
            raise ValueError("first chunk budget must fit within the total stream budget")
        return self
```

| Setting | Default | Measurement |
| --- | ---: | --- |
| `ROUTELENS_REQUEST_TIMEOUT_MS` | 30,000 | Non-stream request from admission through complete response preparation. |
| `ROUTELENS_FIRST_CHUNK_TIMEOUT_MS` | 10,000 | Stream admission through the first normalized choice frame. |
| `ROUTELENS_STREAM_TIMEOUT_MS` | 120,000 | Stream admission through terminal frame, including downstream backpressure. |
| `ROUTELENS_PROVIDER_CONNECT_TIMEOUT_MS` | 2,000 | Per attempt from admission to an upstream connection, including pool wait and connection setup. |
| `ROUTELENS_PROVIDER_RESPONSE_TIMEOUT_MS` | 12,000 | Non-stream attempt admission to validated complete upstream response, including connect. |
| `ROUTELENS_PROVIDER_FIRST_CHUNK_TIMEOUT_MS` | 8,000 | Stream attempt admission to a validated first choice frame, including connect. |
| `ROUTELENS_PROVIDER_STREAM_IDLE_TIMEOUT_MS` | 15,000 | Maximum time actively awaiting the next valid SSE frame after the first. Upstream comments and transport heartbeats leave the timer running. |
| `ROUTELENS_ROUTER_TIMEOUT_MS` | 20 | ONNX queue and inference combined. Expiry selects tier 3. |
| `ROUTELENS_CACHE_TIMEOUT_MS` | 75 | Exact lookup, embedding, semantic lookup, guard and payload read combined. Expiry is a miss. |
| `ROUTELENS_SHADOW_ENQUEUE_TIMEOUT_MS` | 15 | Background Redis Streams submission. |
| `ROUTELENS_SHADOW_JOB_TIMEOUT_MS` | 60,000 | Worker claim through shadow completion, judge and persistence. |

## Telemetry and pricing

Reserve a slot in the bounded telemetry handoff before admitting a request. A full handoff returns HTTP 503 with `gateway_overloaded`, counted separately by an overload counter. Finalize exactly one request record in the reserved slot for each admitted request, including errors and disconnects. An asynchronous writer persists these records in Postgres with `request_id` as the idempotency key. Drain on graceful shutdown. An abrupt process exit can lose unpersisted records. Runtime request handling uses async network clients and keeps synchronous inference off the event loop. The request path has no database wait, shadow provider call or judge call. The analytics API reads Postgres telemetry and evaluated shadow records linked by request ID. Persist the resolved `tenant_id` or null on authentication failure, `completed_at` as a UTC timestamp, the outcome as `success`, `error` or `client_disconnected`, and the pricing table revision when loaded.

| Field | Meaning |
| --- | --- |
| `request_id` | Gateway-generated stable ID used to correlate telemetry and shadow jobs. |
| `cache_hit` | Boolean, true only when the gateway serves a cached response. |
| `cache_similarity`, `cache_guard_passed` | Audited candidate similarity and guard outcome from `CacheResult`. A bypass leaves both null. A lookup without an inspected candidate records null similarity and a false guard outcome. |
| `router_score`, `selected_tier` | Routing decision values, or `null` if no decision was made. |
| `router_reason`, `router_latency_ms` | Routing decision reason and monotonic latency, or `null` if no decision was made. |
| `provider`, `model` | Provider and model of the served completion, falling back to the last admitted attempt on upstream failure. A cache hit retains the stored model and has a null provider. Both are null before either is known. |
| `ttft_ms` | From admission to the first nonempty streamed text, refusal or tool-call name/argument delta. Null when there is no token stream or no such delta. |
| `total_latency_ms` | Monotonic elapsed time from admission through response completion, error or disconnect. |
| `prompt_tokens`, `completion_tokens` | Aggregate actual provider token counts for the request. Zero with no provider attempt. Null for a count if any admitted attempt lacks that count. |
| `estimated_cost_usd` | Sum of estimated charges across all admitted primary-path attempts, including fallback. Zero with no provider attempt. Null if usage or a rate is missing for an admitted attempt. |
| `fallback_triggered` | Boolean, true when a fallback attempt is admitted, including when the primary was skipped. |

Price with a versioned table keyed by provider and concrete model, loaded from `ROUTELENS_PRICING_FILE`. For each attempt use `(prompt_tokens × prompt_usd_per_million + completion_tokens × completion_usd_per_million) / 1_000_000` with decimal arithmetic. Sum before rounding to eight decimal places using round-half-even and retain the pricing revision with telemetry. Shadow worker costs are accounted separately from primary request cost. Customer-facing usage describes the returned completion only.
