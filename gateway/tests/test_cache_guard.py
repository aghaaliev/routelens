import pytest

from gateway.app.cache_guard import semantic_guard_fingerprint


@pytest.mark.parametrize(
    ("text", "candidate"),
    [
        pytest.param(
            "Please describe Alice in 10 words.",
            "Could you describe Alice in 10 words?",
            id="same-entity-and-number",
        ),
        pytest.param(
            "Please describe Beyonce\u0301 in 10 words.",
            "Could you describe Beyoncé in 10 words?",
            id="canonically-equivalent-unicode",
        ),
        pytest.param(
            "describe this item",
            "please describe this item",
            id="no-entities-or-numbers",
        ),
        pytest.param(
            "What is the capital of France?",
            "Tell me the capital of France.",
            id="same-value-query",
        ),
        pytest.param("Describe SKU-001.", "Describe SKU-001.", id="exact-text"),
    ],
)
def test_guard_accepts_matching_values(text: str, candidate: str) -> None:
    fingerprint = semantic_guard_fingerprint(text)
    assert fingerprint is not None
    assert fingerprint == semantic_guard_fingerprint(candidate)


@pytest.mark.parametrize(
    ("text", "candidate"),
    [
        pytest.param("describe Alice", "describe Bob", id="entity"),
        pytest.param("describe alice", "describe bob", id="lowercase-entity"),
        pytest.param("describe New York", "describe New Jersey", id="multiword-entity"),
        pytest.param("describe Alice", "describe it", id="removed-entity"),
        pytest.param("describe it", "describe Alice", id="added-entity"),
        pytest.param("use 10 words", "use 11 words", id="integer"),
        pytest.param("use 10 words", "use ten words twice", id="spelled-number"),
        pytest.param("use 10 words", "use 10.5 words", id="decimal"),
        pytest.param("charge -10 USD", "charge +10 USD", id="sign"),
        pytest.param("charge 10 USD", "charge 10 EUR", id="currency"),
        pytest.param("move 10 kg", "move 10 lb", id="unit"),
        pytest.param("from 10 to 20", "from 20 to 10", id="reordered-values"),
        pytest.param("apply on 2025-10-12", "apply on 2025-12-10", id="date"),
        pytest.param("describe SKU-001", "describe SKU-002", id="identifier"),
        pytest.param("Repeat Hello?", "Repeat Hello.", id="meaningful-punctuation"),
    ],
)
def test_guard_rejects_mismatches(text: str, candidate: str) -> None:
    assert semantic_guard_fingerprint(text) != semantic_guard_fingerprint(candidate)


@pytest.mark.parametrize(
    "text", ["", "hello\x00world", "a" * 8193], ids=["empty", "control", "long"]
)
def test_guard_declines_uncertain_text(text: str) -> None:
    assert semantic_guard_fingerprint(text) is None
