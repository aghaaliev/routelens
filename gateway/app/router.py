"""Evaluate the versioned complexity model off the request event loop."""

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from time import monotonic

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from numpy.typing import NDArray

from .contracts import (
    AssistantMessage,
    ChatCompletionRequest,
    RoutingDecision,
    RoutingReason,
    tier_for_score,
)
from .router_features import (
    DEFAULT_ROUTER_ARTIFACT as DEFAULT_ROUTER_ARTIFACT,
)
from .router_features import (
    TEXT_FEATURES_KEY,
    TextFeaturesMetadata,
    TextVectorizer,
)

logger = logging.getLogger(__name__)

_FEATURE_COUNT = 8
_WORKERS = 2
_CAPACITY = 4  # Running and queued evaluations combined.


def _features(request: ChatCompletionRequest) -> NDArray[np.float32]:
    user_turns = content_chars = last_user_chars = tool_calls = argument_chars = 0
    for message in request.messages:
        chars = len(message.content or "")
        content_chars += chars
        if message.role == "user":
            user_turns += 1
            last_user_chars = chars
        if isinstance(message, AssistantMessage) and message.tool_calls:
            tool_calls += len(message.tool_calls)
            argument_chars += sum(
                len(call.function.arguments) for call in message.tool_calls
            )

    row = [
        len(request.messages),
        user_turns,
        content_chars,
        last_user_chars,
        len(request.tools or ()),
        tool_calls,
        argument_chars,
        request.max_completion_tokens or request.max_tokens or 0,
    ]
    return np.array([row], dtype=np.float32)


def _single_batch_shape(shape: list[int | str | None], tail: list[int]) -> bool:
    return (
        bool(shape)
        and shape[1:] == tail
        and (not isinstance(shape[0], int) or shape[0] == 1)
    )


class _OnnxScorer:
    def __init__(self, path: Path) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

        model_metadata = session.get_modelmeta()
        version: int = model_metadata.version
        if version < 1:
            raise ValueError(
                "the complexity model requires a positive ONNX model_version"
            )
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("the complexity model requires one input and one output")
        text_features = model_metadata.custom_metadata_map.get(TEXT_FEATURES_KEY)
        self._vectorizer = (
            TextVectorizer.from_metadata(
                TextFeaturesMetadata.model_validate_json(text_features)
            )
            if text_features is not None
            else None
        )
        width = (
            self._vectorizer.width if self._vectorizer is not None else _FEATURE_COUNT
        )
        features, score = inputs[0], outputs[0]
        if (
            features.name != "features"
            or features.type != "tensor(float)"
            or not _single_batch_shape(features.shape, [width])
            or score.name != "complexity_score"
            or score.type not in {"tensor(float)", "tensor(double)"}
            or not _single_batch_shape(score.shape, [])
        ):
            raise ValueError(
                "the complexity model has an incompatible tensor signature"
            )

        self.version = version
        with path.open("rb") as artifact:
            self.artifact_digest = file_digest(artifact, "sha256").hexdigest()
        self._session = session

    def __call__(
        self, request: ChatCompletionRequest, options: ort.RunOptions
    ) -> float | None:
        if options.terminate:
            return None
        try:
            if self._vectorizer is None:
                features = _features(request)
            else:
                prompt = next(
                    (
                        message.content
                        for message in reversed(request.messages)
                        if message.role == "user"
                    ),
                    None,
                )
                if prompt is None:
                    return None
                features = self._vectorizer.transform(prompt)
            score: object = self._session.run(
                ["complexity_score"], {"features": features}, options
            )[0]
            if isinstance(score, np.ndarray) and score.shape == (1,):
                return float(score.item())
        except Exception:
            if not options.terminate:
                logger.debug("ONNX complexity inference failed", exc_info=True)
        return None


class ComplexityRouter:
    def __init__(
        self,
        scorer: _OnnxScorer | None,
        *,
        timeout_ms: int,
        clock: Callable[[], float],
    ) -> None:
        self._scorer = scorer
        self._timeout = timeout_ms / 1000
        self._clock = clock
        self._pending: dict[asyncio.Future[float | None], ort.RunOptions] = {}
        self._executor = (
            ThreadPoolExecutor(
                max_workers=_WORKERS, thread_name_prefix="complexity-router"
            )
            if scorer is not None
            else None
        )
        self.model_version = scorer.version if scorer is not None else None
        self.artifact_digest = scorer.artifact_digest if scorer is not None else None

    @classmethod
    async def load(
        cls,
        path: Path | None,
        *,
        timeout_ms: int = 20,
        clock: Callable[[], float] = monotonic,
    ) -> "ComplexityRouter":
        scorer = None
        if path is not None:
            try:
                scorer = await asyncio.to_thread(_OnnxScorer, path)
            except Exception:
                logger.warning(
                    "Unable to load the ONNX complexity model", exc_info=True
                )
        return cls(scorer, timeout_ms=timeout_ms, clock=clock)

    def close(self) -> None:
        if self._executor is not None:
            for options in self._pending.values():
                options.terminate = True
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def _work_finished(self, job: asyncio.Future[float | None]) -> None:
        self._pending.pop(job)

    def _decision(
        self, score: float, reason: RoutingReason, started: float
    ) -> RoutingDecision:
        return RoutingDecision(
            complexity_score=score,
            selected_tier=tier_for_score(score),
            reason=reason,
            router_latency_ms=(self._clock() - started) * 1000,
        )

    async def route(self, request: ChatCompletionRequest) -> RoutingDecision:
        started = self._clock()
        if (
            self._scorer is None
            or self._executor is None
            or len(self._pending) >= _CAPACITY
        ):
            return self._decision(1.0, "router_unavailable", started)

        deadline = started + self._timeout
        options = ort.RunOptions()
        loop = asyncio.get_running_loop()
        job = loop.run_in_executor(self._executor, self._scorer, request, options)
        self._pending[job] = options
        job.add_done_callback(self._work_finished)
        try:
            done, _ = await asyncio.wait(
                {job}, timeout=max(0, deadline - self._clock())
            )
            if not done or self._clock() >= deadline:
                return self._decision(1.0, "router_timeout", started)
            score = None if job.cancelled() else job.result()
            if score is None or not 0 <= score <= 1:
                return self._decision(1.0, "router_unavailable", started)
            return self._decision(score, "onnx_score", started)
        finally:
            # Keep the capacity slot until the executor actually releases the work item.
            if not job.done():
                options.terminate = True
