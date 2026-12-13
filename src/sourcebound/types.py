"""In-memory records passed between loaders, the index, and the API."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Section:
    heading: str
    body: str


@dataclass
class LoadedDocument:
    title: str
    sections: list[Section]

    def canonical_text(self) -> str:
        parts: list[str] = []
        for section in self.sections:
            heading = section.heading.strip()
            body = section.body.strip()
            if heading:
                parts.append(heading)
            if body:
                parts.append(body)
        return "\n\n".join(parts)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    doc_format: str
    section: str
    index: int
    text: str


@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    source: str
    doc_format: str
    content_hash: str
    updated_at: str
    chunk_count: int


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    source: str
    text: str
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass
class Citation:
    n: int
    chunk_id: str
    doc_id: str
    title: str
    section: str
    source: str
    text: str


@dataclass
class IngestResult:
    doc_id: str
    status: str
    chunks: int
    content_hash: str
