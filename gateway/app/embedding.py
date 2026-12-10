"""Evaluate a self-contained text embedding model on bounded CPU workers."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

_WORKERS = 2
_CAPACITY = 4  # Running and queued inferences combined.


def _single_batch(shape: list[int | str | None], rank: int) -> bool:
    return len(shape) == rank and (not isinstance(shape[0], int) or shape[0] == 1)


class _OnnxTextModel:
    def __init__(self, path: Path) -> None:
        artifact = path.read_bytes()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            artifact, sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("the embedding model requires one input and one output")
        text, embedding = inputs[0], outputs[0]
        if (
            text.name != "text"
            or text.type != "tensor(string)"
            or not _single_batch(text.shape, 1)
            or embedding.name != "embedding"
            or embedding.type not in {"tensor(float)", "tensor(double)"}
            or not _single_batch(embedding.shape, 2)
        ):
            raise ValueError("the embedding model has an incompatible tensor signature")
        dimensions: int | str | None = embedding.shape[1]
        if not isinstance(dimensions, int) or dimensions < 1:
            raise ValueError("the embedding model requires a fixed positive vector size")

        self._session = session
        self.dimensions = dimensions
        self.revision = f"onnx-text-v1:{sha256(artifact).hexdigest()}"

    def __call__(self, text: str, options: ort.RunOptions) -> list[float] | None:
        if options.terminate:
            return None
        try:
            result: object = self._session.run(
                ["embedding"], {"text": np.array([text], dtype=object)}, options
            )[0]
            if not isinstance(result, np.ndarray) or result.shape != (1, self.dimensions):
                return None

            vector = result[0].astype(np.float64)
            scale = float(np.max(np.abs(vector)))
            if not np.isfinite(scale) or scale == 0:
                return None
            # Scale first to avoid overflow or underflow when computing the norm.
            vector /= scale
            vector /= np.linalg.norm(vector)
            return [float(value) for value in vector]
        except Exception:
            if not options.terminate:
                logger.debug("ONNX embedding inference failed", exc_info=True)
            return None


class OnnxEmbedder:
    def __init__(self, model: _OnnxTextModel | None) -> None:
        self._model = model
        self._executor = (
            ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="cache-embedding")
            if model is not None
            else None
        )
        self._pending: dict[asyncio.Future[list[float] | None], ort.RunOptions] = {}
        self.dimensions = model.dimensions if model is not None else None
        self.revision = model.revision if model is not None else None

    @classmethod
    async def load(cls, path: Path | None) -> "OnnxEmbedder":
        model = None
        if path is not None:
            try:
                model = await asyncio.to_thread(_OnnxTextModel, path)
            except Exception:
                logger.warning("Unable to load the ONNX embedding model", exc_info=True)
        return cls(model)

    def close(self) -> None:
        if self._executor is not None:
            for options in self._pending.values():
                options.terminate = True
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def _work_finished(self, job: asyncio.Future[list[float] | None]) -> None:
        self._pending.pop(job)

    async def embed(self, text: str) -> list[float] | None:
        if (
            self._model is None
            or self._executor is None
            or len(self._pending) >= _CAPACITY
        ):
            return None

        options = ort.RunOptions()
        loop = asyncio.get_running_loop()
        job = loop.run_in_executor(self._executor, self._model, text, options)
        self._pending[job] = options
        job.add_done_callback(self._work_finished)
        try:
            await asyncio.wait({job})
            return None if job.cancelled() else job.result()
        finally:
            # Hold the capacity slot until the native worker exits after cancellation.
            if not job.done():
                options.terminate = True
