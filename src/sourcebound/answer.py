"""Turn ranked passages into a short answer with [n] citations.

extractive mode quotes the passage. It needs no API key, so the demo still
runs. groq and ollama are optional. If the call fails or the key is missing,
the same extractive draft is used and the response says why.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from sourcebound.refusal import REFUSAL_TEXT
from sourcebound.textutil import split_sentences, tokens
from sourcebound.types import Citation, Hit

logger = logging.getLogger("sourcebound.answer")

SYSTEM_PROMPT = (
    "You answer questions about internal company documents. "
    "Use only the numbered passages. "
    "After each claim, cite the passage like this: the claim [1]. "
    "Put the citation before the period. "
    "If the passages do not contain the answer, reply with exactly: "
    f"{REFUSAL_TEXT}. "
    "Do not add knowledge from outside the passages."
)


@dataclass
class Draft:
    text: str
    citations: list[Citation]
    generator: str
    warning: str | None = None


def generate(
    query: str,
    hits: list[Hit],
    *,
    provider: str,
    groq_api_key: str,
    groq_model: str,
    groq_base_url: str,
    ollama_base_url: str,
    ollama_model: str,
) -> Draft:
    provider = provider.strip().lower()
    if provider == "groq":
        if not groq_api_key.strip():
            draft = extractive_draft(query, hits)
            draft.warning = "GROQ_API_KEY is not set; answered by quoting a passage."
            return draft
        return _llm_or_extractive(
            query,
            hits,
            provider="groq",
            complete=lambda prompt: _groq(
                prompt,
                api_key=groq_api_key,
                model=groq_model,
                base_url=groq_base_url,
            ),
        )
    if provider == "ollama":
        return _llm_or_extractive(
            query,
            hits,
            provider="ollama",
            complete=lambda prompt: _ollama(prompt, base_url=ollama_base_url, model=ollama_model),
        )
    if provider != "extractive":
        draft = extractive_draft(query, hits)
        draft.warning = f"Unknown LLM_PROVIDER {provider!r}; answered by quoting a passage."
        return draft
    return extractive_draft(query, hits)


def extractive_draft(query: str, hits: list[Hit]) -> Draft:
    if not hits:
        return Draft(REFUSAL_TEXT, [], "extractive")
    # Quote the top passage only. A second quote usually just shares a stray word.
    sentence = _best_sentence(query, hits[0].text)
    if sentence is None:
        return Draft(REFUSAL_TEXT, [], "extractive")
    return Draft(attach_citation(sentence, 1), [_citation(1, hits[0])], "extractive")


def attach_citation(sentence: str, number: int) -> str:
    stripped = sentence.strip()
    marker = f"[{number}]"
    if stripped.endswith((".", "!", "?")):
        return f"{stripped[:-1]} {marker}{stripped[-1]}"
    return f"{stripped} {marker}"


def _llm_or_extractive(query: str, hits: list[Hit], *, provider: str, complete) -> Draft:
    citations = [_citation(number, hit) for number, hit in enumerate(hits[:5], start=1)]
    if not citations:
        return Draft(REFUSAL_TEXT, [], provider)
    prompt = _user_prompt(query, citations)
    try:
        text = complete(prompt).strip()
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        logger.warning("%s request failed: %s", provider, exc)
        draft = extractive_draft(query, hits)
        draft.warning = f"{provider} request failed; answered by quoting a passage."
        return draft
    if not text:
        draft = extractive_draft(query, hits)
        draft.warning = f"{provider} returned an empty answer; answered by quoting a passage."
        return draft
    return Draft(text, citations, provider)


def _user_prompt(query: str, citations: list[Citation]) -> str:
    blocks = [f"[{item.n}] {item.title} / {item.section}\n{item.text}" for item in citations]
    passages = "\n\n".join(blocks)
    return f"Passages:\n{passages}\n\nQuestion: {query}"


def _groq(prompt: str, *, api_key: str, model: str, base_url: str) -> str:
    response = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "temperature": 0,
            "max_tokens": 400,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return str(response.json()["choices"][0]["message"]["content"])


def _ollama(prompt: str, *, base_url: str, model: str) -> str:
    response = httpx.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60.0,
    )
    response.raise_for_status()
    return str(response.json()["message"]["content"])


def _citation(number: int, hit: Hit) -> Citation:
    return Citation(
        n=number,
        chunk_id=hit.chunk_id,
        doc_id=hit.doc_id,
        title=hit.title,
        section=hit.section,
        source=hit.source,
        text=hit.text,
    )


def _best_sentence(query: str, text: str) -> str | None:
    sentences = split_sentences(text)
    if not sentences:
        return None
    # Skip a bare heading ("Leave policy.") but keep a short rule
    # ("Carried days expire on 31 March.").
    pool = [sentence for sentence in sentences if len(sentence) >= 20] or sentences
    query_tokens = tokens(query)

    def sort_key(sentence: str) -> tuple[float, int, int]:
        present = set(tokens(sentence))
        hits = [token for token in query_tokens if token in present]
        longest = max((len(token) for token in hits), default=0)
        coverage = (len(hits) / len(query_tokens)) if query_tokens else 0.0
        return (coverage, len(hits), longest)

    return max(pool, key=sort_key)
