"""Shared text features for training and serving the bundled complexity model."""

import re
from dataclasses import dataclass
from math import log1p
from pathlib import Path
from typing import Annotated, Final, Literal, Self
from unicodedata import normalize

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_ROUTER_ARTIFACT = (
    Path(__file__).resolve().parents[2] / "ml_router" / "artifacts" / "complexity.onnx"
)
TEXT_FEATURES_KEY = "routelens.text_features"
MAX_PROMPT_CHARACTERS: Final = 4096
STRUCTURAL_FEATURES = (
    "log_characters",
    "log_words",
    "log_lines",
    "log_sentence_punctuation",
    "log_digits",
    "log_code_punctuation",
    "log_separators",
    "unique_word_fraction",
)

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?|\d+")
_SENTENCE_PUNCTUATION = re.compile(r"[.!?]")
_DIGIT = re.compile(r"\d")
_CODE_PUNCTUATION = re.compile(r"[{}\[\]<>`=_*/+%]")
_SEPARATOR = re.compile(r"[,;:]")


class TextFeaturesMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    feature_contract: Literal["text_ngrams_v1"] = "text_ngrams_v1"
    max_prompt_characters: Literal[4096] = MAX_PROMPT_CHARACTERS
    structural_features: tuple[str, ...] = STRUCTURAL_FEATURES
    vocabulary: Annotated[tuple[str, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_layout(self) -> Self:
        if self.structural_features != STRUCTURAL_FEATURES:
            raise ValueError("unknown router structural feature layout")
        if len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("router vocabulary contains duplicate terms")
        return self


def analyze_prompt(prompt: str) -> tuple[tuple[float, ...], set[str]]:
    if len(prompt) > MAX_PROMPT_CHARACTERS:
        # Retain both the opening request and constraints at the end of long inputs.
        half = MAX_PROMPT_CHARACTERS // 2
        prompt = f"{prompt[:half]}\n{prompt[-(half - 1) :]}"
    text = normalize("NFKC", prompt).casefold()
    words = ["<number>" if word.isdecimal() else word for word in _WORD.findall(text)]
    unique_words = set(words)
    structural = (
        log1p(len(prompt)),
        log1p(len(words)),
        log1p(prompt.count("\n")),
        log1p(len(_SENTENCE_PUNCTUATION.findall(text))),
        log1p(len(_DIGIT.findall(text))),
        log1p(len(_CODE_PUNCTUATION.findall(text))),
        log1p(len(_SEPARATOR.findall(text))),
        len(unique_words) / max(1, len(words)),
    )
    terms = unique_words | {f"{left} {right}" for left, right in zip(words, words[1:])}
    for word in unique_words:
        if word == "<number>":
            continue
        bounded = f"^{word}$"
        terms.update(f"#{bounded[i : i + 3]}" for i in range(len(bounded) - 2))
    return structural, terms


@dataclass(frozen=True, slots=True)
class TextVectorizer:
    indices: dict[str, int]

    @classmethod
    def from_metadata(cls, metadata: TextFeaturesMetadata) -> Self:
        return cls(
            {
                term: index
                for index, term in enumerate(
                    metadata.vocabulary, len(STRUCTURAL_FEATURES)
                )
            }
        )

    @property
    def width(self) -> int:
        return len(STRUCTURAL_FEATURES) + len(self.indices)

    def transform(self, prompt: str) -> NDArray[np.float32]:
        structural, terms = analyze_prompt(prompt)
        row = np.zeros((1, self.width), dtype=np.float32)
        row[0, : len(STRUCTURAL_FEATURES)] = structural
        for term in terms:
            if (index := self.indices.get(term)) is not None:
                row[0, index] = 1.0
        return row
