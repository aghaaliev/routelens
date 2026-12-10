"""Train, export, and evaluate the offline RouteLens complexity classifier."""

import argparse
import asyncio
import json
import re
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from unicodedata import normalize

import numpy as np
import onnx
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from threadpoolctl import threadpool_limits

from gateway.app.contracts import ChatCompletionRequest, Nonempty, TextMessage, Tier
from gateway.app.router import ComplexityRouter
from gateway.app.router_features import (
    STRUCTURAL_FEATURES,
    TEXT_FEATURES_KEY,
    TextFeaturesMetadata,
    TextVectorizer,
    analyze_prompt,
)

type Split = Literal["train", "validation", "test"]
type FloatMatrix = NDArray[np.float32]

ROOT = Path(__file__).resolve().parent
SPLITS: tuple[Split, ...] = ("train", "validation", "test")
TIERS: tuple[Tier, ...] = ("tier_1", "tier_2", "tier_3")
TIER_INDICES = tuple(range(len(TIERS)))
REGULARIZATION = (20.0, 4.0, 1.0, 0.25, 0.0625)
MODEL_VERSION = 1
MIN_DOCUMENT_FREQUENCY = 2
MAX_VOCABULARY = 2400


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: Nonempty
    tier: Tier
    split: Split
    group: Nonempty


def load_dataset(path: Path) -> tuple[dict[Split, list[Example]], str]:
    source = path.read_bytes()
    splits: dict[Split, list[Example]] = {split: [] for split in SPLITS}
    prompt_keys: set[str] = set()
    group_splits: dict[str, Split] = {}
    for lineno, line in enumerate(source.splitlines(), start=1):
        example = Example.model_validate_json(line)
        prompt_key = re.sub(
            r"\W+", " ", normalize("NFKC", example.prompt).casefold()
        ).strip()
        if not prompt_key or prompt_key in prompt_keys:
            raise ValueError(
                f"blank or duplicate normalized prompt on dataset line {lineno}"
            )
        prompt_keys.add(prompt_key)
        group = normalize("NFKC", example.group).casefold().strip()
        if not group:
            raise ValueError(f"blank scenario group on dataset line {lineno}")
        if group_splits.setdefault(group, example.split) != example.split:
            raise ValueError(
                f"dataset group {example.group!r} appears in more than one split"
            )
        splits[example.split].append(example)

    if len(prompt_keys) < 600:
        raise ValueError("the router dataset requires at least 600 distinct prompts")
    for split, rows in splits.items():
        counts = Counter(row.tier for row in rows)
        if set(counts) != set(TIERS) or len(set(counts.values())) != 1:
            raise ValueError(
                f"the {split} split must contain an equal number of each tier"
            )
    return splits, sha256(source).hexdigest()


def build_metadata(train: list[Example]) -> TextFeaturesMetadata:
    document_frequency: Counter[str] = Counter()
    for row in train:
        _, terms = analyze_prompt(row.prompt)
        document_frequency.update(terms)
    ranked = sorted(
        document_frequency, key=lambda term: (-document_frequency[term], term)
    )
    vocabulary = tuple(
        term for term in ranked if document_frequency[term] >= MIN_DOCUMENT_FREQUENCY
    )
    return TextFeaturesMetadata(vocabulary=vocabulary[:MAX_VOCABULARY])


def features(rows: list[Example], vectorizer: TextVectorizer) -> FloatMatrix:
    return np.concatenate([vectorizer.transform(row.prompt) for row in rows])


def targets(rows: list[Example]) -> list[int]:
    return [TIERS.index(row.tier) for row in rows]


def fit_model(
    train: FloatMatrix,
    train_labels: list[int],
    validation: FloatMatrix,
    validation_labels: list[int],
) -> tuple[FloatMatrix, FloatMatrix, float, list[dict[str, float]]]:
    structural = len(STRUCTURAL_FEATURES)
    mean = train[:, :structural].mean(axis=0)
    scale = np.maximum(train[:, :structural].std(axis=0), 0.5)
    for matrix in (train, validation):
        matrix[:, :structural] = (matrix[:, :structural] - mean) / scale

    validation_results: list[dict[str, float]] = []
    best_f1 = -1.0
    best: LogisticRegression | None = None
    with threadpool_limits(limits=1):
        for alpha in REGULARIZATION:
            model = LogisticRegression(alpha=alpha, max_iter=1000, tol=1e-7)
            model.fit(train, train_labels)
            if tuple(model.classes_) != TIER_INDICES or np.any(
                model.n_iter_ >= model.max_iter
            ):
                raise RuntimeError(
                    "the complexity classifier failed to converge for all tiers"
                )
            prediction = model.predict(validation)
            macro_f1 = float(f1_score(validation_labels, prediction, average="macro"))
            validation_results.append({"alpha": alpha, "macro_f1": macro_f1})
            if macro_f1 > best_f1:
                best, best_f1 = model, macro_f1

    assert best is not None
    # Fold the train-only standardization into the learned weights and bias.
    weights = best.coef_.T.copy()
    weights[:structural] /= scale[:, None]
    bias = best.intercept_ - mean @ weights[:structural]
    return (
        weights.astype(np.float32),
        bias.astype(np.float32),
        best.alpha,
        validation_results,
    )


def export_onnx(
    path: Path, weights: FloatMatrix, bias: FloatMatrix, metadata: TextFeaturesMetadata
) -> None:
    graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["features", "weights", "bias"], ["logits"]),
            helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
            helper.make_node("ArgMax", ["logits"], ["tier"], axis=1, keepdims=0),
            helper.make_node("MatMul", ["probabilities", "anchors"], ["ordinal_mean"]),
            helper.make_node("Gather", ["lower_bounds", "tier"], ["lower"]),
            helper.make_node("Gather", ["upper_bounds", "tier"], ["upper"]),
            helper.make_node("Max", ["ordinal_mean", "lower"], ["bounded_below"]),
            helper.make_node("Min", ["bounded_below", "upper"], ["complexity_score"]),
        ],
        "routelens-trained-complexity",
        [
            helper.make_tensor_value_info(
                "features", TensorProto.FLOAT, ["N", weights.shape[0]]
            )
        ],
        [helper.make_tensor_value_info("complexity_score", TensorProto.FLOAT, ["N"])],
        initializer=[
            numpy_helper.from_array(weights, "weights"),
            numpy_helper.from_array(bias, "bias"),
            helper.make_tensor("anchors", TensorProto.FLOAT, [3], [0.0, 0.5, 1.0]),
            helper.make_tensor(
                "lower_bounds", TensorProto.FLOAT, [3], [0.0, 0.33, 0.67]
            ),
            helper.make_tensor(
                "upper_bounds", TensorProto.FLOAT, [3], [0.329999, 0.669999, 1.0]
            ),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="routelens.ml_router.train",
        ir_version=8,
        model_version=MODEL_VERSION,
        opset_imports=[helper.make_opsetid("", 13)],
    )
    helper.set_model_props(model, {TEXT_FEATURES_KEY: metadata.model_dump_json()})
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


async def predict(path: Path, rows: list[Example]) -> list[int]:
    router = await ComplexityRouter.load(path, timeout_ms=1000)
    try:
        result: list[int] = []
        for row in rows:
            request = ChatCompletionRequest(
                model="routelens-auto",
                messages=[TextMessage(role="user", content=row.prompt)],
            )
            decision = await router.route(request)
            if decision.reason != "onnx_score":
                raise RuntimeError(
                    f"held-out inference degraded with {decision.reason}"
                )
            result.append(TIERS.index(decision.selected_tier))
        return result
    finally:
        router.close()


def evaluate(labels: list[int], prediction: list[int]) -> dict[str, object]:
    precision, recall, tier_f1, support = precision_recall_fscore_support(
        labels, prediction, labels=TIER_INDICES, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, prediction)),
        "macro_f1": float(tier_f1.mean()),
        "per_tier": {
            tier: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(n),
            }
            for tier, p, r, f, n in zip(
                TIERS, precision, recall, tier_f1, support, strict=True
            )
        },
        "confusion_matrix": {
            "labels": TIERS,
            "rows": confusion_matrix(labels, prediction, labels=TIER_INDICES).tolist(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    output_dir: Path = args.output_dir

    splits, dataset_digest = load_dataset(args.dataset)
    train, validation, test = (splits[split] for split in SPLITS)
    metadata = build_metadata(train)
    vectorizer = TextVectorizer.from_metadata(metadata)
    weights, bias, selected_alpha, validation_results = fit_model(
        features(train, vectorizer),
        targets(train),
        features(validation, vectorizer),
        targets(validation),
    )

    artifact_dir = output_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="router-training-", dir=output_dir) as temporary:
        workspace = Path(temporary)
        artifact = workspace / "complexity.onnx"
        export_onnx(artifact, weights, bias, metadata)
        prediction = asyncio.run(predict(artifact, test))
        offline_prediction = np.argmax(
            features(test, vectorizer) @ weights + bias, axis=1
        )
        if prediction != offline_prediction.tolist():
            raise RuntimeError("ONNX router tiers disagree with the fitted classifier")

        report = {
            "artifact_sha256": sha256(artifact.read_bytes()).hexdigest(),
            "dataset_sha256": dataset_digest,
            "evaluated_split": "test",
            "split_counts": {
                split: {tier: sum(row.tier == tier for row in rows) for tier in TIERS}
                for split, rows in splits.items()
            },
            "split_group_counts": {
                split: len({row.group for row in rows}) for split, rows in splits.items()
            },
            "vocabulary_size": len(metadata.vocabulary),
            "model_version": MODEL_VERSION,
            "classifier": "Multinomial logistic regression",
            "scikit_learn_version": version("scikit-learn"),
            "onnxruntime_version": version("onnxruntime"),
            "selected_alpha": selected_alpha,
            "validation_candidates": validation_results,
            **evaluate(targets(test), prediction),
        }
        metrics_path, metadata_path = (
            workspace / "eval_metrics.json",
            workspace / "metadata.json",
        )
        metrics_json = json.dumps(report, indent=2)
        metrics_path.write_text(f"{metrics_json}\n", encoding="utf-8")
        metadata_path.write_text(
            f"{metadata.model_dump_json(indent=2)}\n", encoding="utf-8"
        )
        artifact.replace(artifact_dir / artifact.name)
        metadata_path.replace(artifact_dir / metadata_path.name)
        metrics_path.replace(output_dir / metrics_path.name)

    print(metrics_json)


if __name__ == "__main__":
    main()
