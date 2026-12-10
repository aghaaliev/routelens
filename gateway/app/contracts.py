"""RouteLens protocol and internal contracts defined in docs/SPEC.md."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator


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


Tier = Literal["tier_1", "tier_2", "tier_3"]
RoutingReason = Literal["onnx_score", "router_timeout", "router_unavailable"]
JudgeWinner = Literal["primary", "shadow", "tie"]


def tier_for_score(score: float) -> Tier:
    if score >= 0.67:
        return "tier_3"
    if score >= 0.33:
        return "tier_2"
    return "tier_1"


class RoutingDecision(Contract):
    complexity_score: UnitScore
    selected_tier: Tier
    reason: RoutingReason
    router_latency_ms: Milliseconds

    @model_validator(mode="after")
    def validate_tier(self) -> Self:
        if self.reason != "onnx_score" and self.complexity_score != 1:
            raise ValueError("router degradation requires complexity_score=1")
        if self.selected_tier != tier_for_score(self.complexity_score):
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

    @field_serializer("cost_delta_usd", when_used="json")
    def serialize_cost_delta(self, value: Decimal) -> str:
        return format(value, ".8f")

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
