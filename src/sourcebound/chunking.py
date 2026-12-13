"""Split a document on its headings, then pack long sections with overlap.

A section shorter than the cap stays one chunk, so a citation is the whole
rule rather than a sliced sentence. Longer sections pack on paragraph
boundaries, then sentences, then words. The next chunk starts with a short
tail of the previous one so a sentence on the boundary is still complete
in at least one chunk.
"""

from __future__ import annotations

import hashlib

from sourcebound.textutil import normalize_whitespace, split_sentences
from sourcebound.types import Chunk, LoadedDocument

_MIN_CHUNK = 80


def chunk_document(
    document: LoadedDocument,
    *,
    doc_id: str,
    source: str,
    doc_format: str,
    max_chars: int,
    overlap: int,
) -> list[Chunk]:
    if max_chars < _MIN_CHUNK:
        raise ValueError(f"chunk_max_chars must be at least {_MIN_CHUNK}")
    pieces: list[tuple[str, str]] = []
    for section in document.sections:
        heading = section.heading.strip()
        body = normalize_whitespace(section.body)
        if not body:
            continue
        budget = max(_MIN_CHUNK, max_chars - len(heading) - 4)
        for part in split_text(body, max_chars=budget, overlap=overlap):
            text = _compose(heading, part)
            if text:
                pieces.append((heading, text))
    chunks: list[Chunk] = []
    for index, (heading, text) in enumerate(pieces):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}/{index:04d}-{digest}",
                doc_id=doc_id,
                title=document.title,
                source=source,
                doc_format=doc_format,
                section=heading,
                index=index,
                text=text,
            )
        )
    return chunks


def split_text(text: str, *, max_chars: int, overlap: int) -> list[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    overlap = max(0, min(overlap, max_chars // 3))
    if len(text) <= max_chars:
        return [text]
    units = _split_units(text)
    if len(units) == 1:
        return _split_words(text, max_chars, overlap)
    return _pack(units, max_chars, overlap, separator="\n\n" if "\n\n" in text else " ")


def _compose(heading: str, body: str) -> str:
    body = body.strip()
    heading = heading.strip()
    if heading and body:
        head = heading if heading.endswith((".", "!", "?")) else f"{heading}."
        return f"{head}\n\n{body}"
    return body


def _split_units(text: str) -> list[str]:
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    if len(paragraphs) > 1:
        return paragraphs
    sentences = split_sentences(text)
    if len(sentences) > 1:
        return sentences
    return [text]


def _pack(units: list[str], max_chars: int, overlap: int, separator: str) -> list[str]:
    chunks: list[str] = []
    buf = ""
    for unit in units:
        if len(unit) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.extend(split_text(unit, max_chars=max_chars, overlap=overlap))
            continue
        candidate = unit if not buf else f"{buf}{separator}{unit}"
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        chunks.append(buf)
        prefix = _word_tail(buf, overlap)
        buf = f"{prefix}{separator}{unit}".strip() if prefix else unit
        if len(buf) > max_chars:
            buf = unit
    if buf:
        chunks.append(buf)
    return [chunk for chunk in chunks if chunk.strip()]


def _split_words(text: str, max_chars: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    buf = ""
    for word in words:
        if len(word) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            start = 0
            step = max(1, max_chars - overlap)
            while start < len(word):
                chunks.append(word[start : start + max_chars])
                start += step
            continue
        candidate = word if not buf else f"{buf} {word}"
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        chunks.append(buf)
        prefix = _word_tail(buf, overlap)
        buf = f"{prefix} {word}".strip() if prefix else word
        if len(buf) > max_chars:
            buf = word
    if buf:
        chunks.append(buf)
    return chunks


def _word_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    cut = text[-overlap:]
    space = cut.find(" ")
    if 0 <= space < len(cut) - 1:
        cut = cut[space + 1 :]
    return cut.strip()
