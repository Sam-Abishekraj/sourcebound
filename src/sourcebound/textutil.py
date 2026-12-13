"""Token and sentence helpers shared by retrieval, answering, and verification."""

from __future__ import annotations

import re

# Small list on purpose. Negation and time words stay, because policies hinge on them.
STOPWORDS = frozenset(
    """
    a an the of to and or for in on at by from with as is are was were be been being
    it this that these those i we you they our your their me my
    if then so than into over about
    what which who how when where why
    do does did can could should would will
    """.split()
)

_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def tokens(text: str) -> list[str]:
    return [
        match.group(0).lower()
        for match in _TOKEN.finditer(text)
        if match.group(0).lower() not in STOPWORDS
    ]


def split_sentences(text: str) -> list[str]:
    cleaned = " ".join(text.replace("\n", " ").split())
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE.split(cleaned) if part.strip()]


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
