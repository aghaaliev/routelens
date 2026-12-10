"""Protect semantic cache reuse when the subject text stays the same."""

import re
from hashlib import sha256
from unicodedata import normalize

_MAX_GUARD_TEXT_LENGTH = 8_192
_COURTESY_PREFIX = re.compile(
    r"(?:[Pp]lease|(?:[Cc]an|[Cc]ould|[Ww]ould) you(?: please)?) "
)
_VALUE_QUERY_PREFIX = re.compile(r"(?:[Ww]hat is|[Tt]ell me) ")
_COMMAND = re.compile(
    r"(?:answer|calculate|compare|define|describe|explain|find|give|identify|list|name|"
    r"provide|repeat|return|show|summarize|tell|translate|write) ",
    re.ASCII | re.IGNORECASE,
)
_EXPLANATION_COMMANDS = frozenset({"define", "describe", "explain", "summarize"})
_OUTPUT_LENGTH = re.compile(r" in [0-9]+ (?:words?|sentences?|paragraphs?)[.?]\Z")


def _sentence_body(text: str) -> str:
    last_word = text.rsplit(" ", 1)[-1]
    if len(last_word) > 2 and last_word[-1] in ".?" and last_word[:-1].isalpha():
        return text[:-1]
    return text


def semantic_guard_fingerprint(text: str) -> str | None:
    """Fingerprint protected text after recognizing a narrow set of request phrases.

    An English command can begin with a courtesy such as ``Please`` or ``Could
    you``. Value queries may begin with ``What is`` or ``Tell me``. Normalize
    prose sentence marks in these queries and after an explicit explanation
    length. The comparison preserves subject case, order, units, signs, numeric
    separators and identifier punctuation, including values the guard cannot
    classify. Prompts with nonprintable characters or more than 8192 characters
    use exact lookup only.
    """
    if not text or len(text) > _MAX_GUARD_TEXT_LENGTH or not text.isprintable():
        return None

    text = normalize("NFC", text)
    courtesy = _COURTESY_PREFIX.match(text)
    body = text[courtesy.end() :] if courtesy else text
    query = _VALUE_QUERY_PREFIX.match(body)
    command = _COMMAND.match(body)
    if query and body[query.end() :]:
        protected = "query\0" + _sentence_body(body[query.end() :])
    elif command and body[command.end() :]:
        verb = command[0][:-1].lower()
        subject = body[command.end() :]
        if verb in _EXPLANATION_COMMANDS and _OUTPUT_LENGTH.search(subject):
            subject = subject[:-1]
        protected = f"command\0{verb} {subject}"
    else:
        protected = "text\0" + text
    return sha256(
        b"routelens-semantic-guard-v1\0" + protected.encode("utf-8")
    ).hexdigest()
