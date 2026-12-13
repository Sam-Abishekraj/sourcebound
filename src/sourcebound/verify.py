"""Check that each cited sentence is actually supported by its passage.

This is a lexical check, not a model. It keeps the demo and the tests
independent of a third neural net, and the failure mode is easy to explain.

A sentence is supported when both of these hold:

1. Every digit-run in the sentence also appears in the cited passage.
   Changing 18 days to 19 days fails even if the rest of the words match.
2. At least `min_overlap` of the sentence's content words appear in the
   passage. Citation markers like [1] are removed first, so the marker
   itself is not treated as a number that has to be in the passage.

The evidence for a sentence is the union of the passages it cites. A sentence
with no citation, or a citation number we did not return, is unsupported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sourcebound.textutil import split_sentences, tokens
from sourcebound.types import Citation

_CITE = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"\d+")


@dataclass
class Claim:
    sentence: str
    citation_ns: list[int]
    supported: bool
    score: float


@dataclass
class Verification:
    status: str
    answer: str
    claims: list[Claim]


def support_score(sentence: str, evidence: str) -> float:
    claim_tokens = tokens(sentence)
    if not claim_tokens:
        return 0.0
    claim_numbers = set(_NUMBER.findall(sentence))
    if not claim_numbers <= set(_NUMBER.findall(evidence)):
        return 0.0
    evidence_tokens = set(tokens(evidence))
    hits = sum(1 for token in claim_tokens if token in evidence_tokens)
    return hits / len(claim_tokens)


def verify(answer: str, citations: list[Citation], *, min_overlap: float) -> Verification:
    by_n = {citation.n: citation for citation in citations}
    claims: list[Claim] = []
    for sentence in split_sentences(answer):
        numbers = _unique_ints(_CITE.findall(sentence))
        cleaned = _CITE.sub(" ", sentence)
        cleaned = " ".join(cleaned.split()).strip()
        if not cleaned:
            continue
        if not numbers:
            claims.append(Claim(sentence.strip(), [], False, 0.0))
            continue
        evidence_parts: list[str] = []
        missing = False
        for number in numbers:
            citation = by_n.get(number)
            if citation is None:
                missing = True
                break
            evidence_parts.append(citation.text)
        if missing:
            claims.append(Claim(sentence.strip(), numbers, False, 0.0))
            continue
        score = support_score(cleaned, "\n".join(evidence_parts))
        claims.append(Claim(sentence.strip(), numbers, score >= min_overlap, score))

    supported = [claim for claim in claims if claim.supported]
    if not supported:
        return Verification(status="unsupported", answer="", claims=claims)
    status = "verified" if len(supported) == len(claims) else "partial"
    return Verification(
        status=status,
        answer=" ".join(claim.sentence for claim in supported),
        claims=claims,
    )


def _unique_ints(values: list[str]) -> list[int]:
    seen: set[int] = set()
    ordered: list[int] = []
    for value in values:
        number = int(value)
        if number not in seen:
            seen.add(number)
            ordered.append(number)
    return ordered
