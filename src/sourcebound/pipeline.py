"""Ingest, search, and ask.

Ingest writes SQLite first, then Qdrant. On startup the two are compared by
chunk id. If they differ, Qdrant is rebuilt from SQLite. The content hash
includes the chunk size, so changing the chunk settings is not a silent no-op.

Search runs dense and BM25, fuses them with RRF, then reranks. Ask refuses
before generation when the top cross-encoder logit is under the threshold,
and again after verification if no cited sentence survives.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import QdrantClient

from sourcebound.answer import Draft, generate
from sourcebound.bm25 import BM25Index
from sourcebound.chunking import chunk_document
from sourcebound.config import Settings
from sourcebound.fusion import reciprocal_rank_fusion
from sourcebound.loaders import SUPPORTED_SUFFIXES, load_path
from sourcebound.refusal import REFUSAL_TEXT, should_refuse
from sourcebound.registry import Registry
from sourcebound.types import Citation, Hit, IngestResult
from sourcebound.vectorstore import VectorStore
from sourcebound.verify import Claim, verify

logger = logging.getLogger("sourcebound.pipeline")

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


@dataclass
class AskResult:
    answer: str
    refused: bool
    citations: list[Citation]
    claims: list[Claim]
    verification_status: str
    generator: str
    warning: str | None
    timings_ms: dict[str, float]
    top_score: float | None
    hits: list[Hit]


class Engine:
    def __init__(
        self,
        settings: Settings,
        *,
        client: QdrantClient | None = None,
        embedder: object | None = None,
        reranker: object | None = None,
    ) -> None:
        self.settings = settings
        settings.data_path().mkdir(parents=True, exist_ok=True)
        self.registry = Registry(settings.data_path() / "sourcebound.sqlite")
        if client is not None:
            self.client = client
        elif settings.qdrant_path:
            path = Path(settings.qdrant_path)
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))
        else:
            self.client = _connect_remote(settings.qdrant_url)
        self.vectors = VectorStore(self.client, settings.qdrant_collection)
        self._embedder = embedder
        self._reranker = reranker
        self._bm25: BM25Index | None = None

    def close(self) -> None:
        self.registry.close()
        self.client.close()

    def startup(self) -> None:
        self.reconcile()
        if self.settings.ingest_on_start:
            corpus = self.settings.corpus_path()
            if not corpus.is_dir():
                raise FileNotFoundError(f"corpus directory not found: {corpus}")
            results = self.ingest_dir(corpus)
            created = sum(1 for item in results if item.status == "created")
            logger.info("startup ingest: %s files, %s new", len(results), created)

    @property
    def embedder(self):
        if self._embedder is None:
            from sourcebound.embeddings import Embedder

            self._embedder = Embedder(self.settings.embedding_model)
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            from sourcebound.rerank import Reranker

            self._reranker = Reranker(self.settings.rerank_model)
        return self._reranker

    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            self._bm25 = BM25Index(self.registry.all_chunks())
        return self._bm25

    def reconcile(self) -> None:
        db_ids = set(self.registry.chunk_ids())
        vec_ids = set(self.vectors.chunk_ids()) if self.vectors.exists() else set()
        if not db_ids and not vec_ids:
            return
        stored_model = self.registry.get_meta("embedding_model")
        if stored_model == self.settings.embedding_model and db_ids == vec_ids:
            return
        logger.info("rebuilding Qdrant from SQLite (%s chunks)", len(db_ids))
        chunks = self.registry.all_chunks()
        dim = self.embedder.dim
        if self.vectors.exists():
            self.client.delete_collection(self.vectors.collection)
        self.vectors.ensure_collection(dim)
        if chunks:
            vectors = self.embedder.embed_passages([chunk.text for chunk in chunks])
            self.vectors.upsert(chunks, vectors)
        self.registry.set_meta("embedding_model", self.settings.embedding_model)

    def ingest_dir(self, directory: Path) -> list[IngestResult]:
        files = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )
        return [self.ingest_path(path) for path in files]

    def ingest_path(self, path: Path, doc_id: str | None = None) -> IngestResult:
        path = path.resolve()
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"unsupported file type: {suffix or path.name}")
        loaded = load_path(path)
        text = loaded.canonical_text()
        if not text.strip():
            raise ValueError(f"no text extracted from {path.name}")
        doc_id = doc_id or path.stem
        digest = _content_hash(
            text, self.settings.chunk_max_chars, self.settings.chunk_overlap_chars
        )
        existing = self.registry.get_document(doc_id)
        if existing and existing.content_hash == digest:
            return IngestResult(doc_id, "unchanged", existing.chunk_count, digest)
        chunks = chunk_document(
            loaded,
            doc_id=doc_id,
            source=str(path),
            doc_format=suffix.lstrip("."),
            max_chars=self.settings.chunk_max_chars,
            overlap=self.settings.chunk_overlap_chars,
        )
        if not chunks:
            raise ValueError(f"no chunks produced from {path.name}")
        self.registry.replace_document(
            doc_id=doc_id,
            title=loaded.title,
            source=str(path),
            doc_format=suffix.lstrip("."),
            content_hash=digest,
            updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            chunks=chunks,
        )
        self._sync_doc(doc_id)
        self._bm25 = None
        status = "updated" if existing else "created"
        logger.info("%s %s (%s chunks)", status, doc_id, len(chunks))
        return IngestResult(doc_id, status, len(chunks), digest)

    def delete(self, doc_id: str) -> bool:
        if self.registry.get_document(doc_id) is None:
            return False
        self.registry.delete_document(doc_id)
        self.vectors.delete_doc(doc_id)
        self._bm25 = None
        logger.info("deleted %s", doc_id)
        return True

    def retrieve(
        self, query: str, mode: str = "hybrid_rerank"
    ) -> tuple[list[Hit], dict[str, float]]:
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode: {mode}")
        timings = {
            "embed_ms": 0.0,
            "dense_ms": 0.0,
            "bm25_ms": 0.0,
            "fusion_ms": 0.0,
            "rerank_ms": 0.0,
        }
        by_id = {chunk.chunk_id: chunk for chunk in self.registry.all_chunks()}
        if not by_id:
            return [], timings

        dense_pairs: list[tuple[str, float]] = []
        sparse_pairs: list[tuple[str, float]] = []
        if mode in {"dense", "hybrid", "hybrid_rerank"}:
            started = time.perf_counter()
            query_vector = self.embedder.embed_query(query)
            timings["embed_ms"] = _ms(started)
            started = time.perf_counter()
            dense_pairs = self.vectors.search(query_vector, self.settings.candidate_k)
            timings["dense_ms"] = _ms(started)
        if mode in {"bm25", "hybrid", "hybrid_rerank"}:
            started = time.perf_counter()
            sparse_pairs = self.bm25().search(query, self.settings.candidate_k)
            timings["bm25_ms"] = _ms(started)

        started = time.perf_counter()
        fused: list[tuple[str, float]] = []
        if mode == "dense":
            order = dense_pairs
        elif mode == "bm25":
            order = sparse_pairs
        else:
            fused = reciprocal_rank_fusion(
                [[item_id for item_id, _ in dense_pairs], [item_id for item_id, _ in sparse_pairs]],
                k=self.settings.rrf_k,
            )
            order = fused
        timings["fusion_ms"] = _ms(started)

        dense_scores = dict(dense_pairs)
        sparse_scores = dict(sparse_pairs)
        fused_scores = dict(fused)
        ranked_ids = [item_id for item_id, _ in order if item_id in by_id][
            : self.settings.candidate_k
        ]
        rerank_scores: dict[str, float] = {}
        if mode == "hybrid_rerank" and ranked_ids:
            started = time.perf_counter()
            texts = [by_id[item_id].text for item_id in ranked_ids]
            scores = self.reranker.rerank(query, texts)
            rerank_scores = dict(zip(ranked_ids, scores, strict=True))
            ranked_ids = sorted(ranked_ids, key=lambda item_id: (-rerank_scores[item_id], item_id))
            timings["rerank_ms"] = _ms(started)

        hits: list[Hit] = []
        for item_id in ranked_ids:
            chunk = by_id[item_id]
            hits.append(
                Hit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    section=chunk.section,
                    source=chunk.source,
                    text=chunk.text,
                    dense_score=dense_scores.get(item_id),
                    bm25_score=sparse_scores.get(item_id),
                    rrf_score=fused_scores.get(item_id),
                    rerank_score=rerank_scores.get(item_id),
                )
            )
        return hits, timings

    def ask(self, query: str, mode: str = "hybrid_rerank") -> AskResult:
        hits, timings = self.retrieve(query, mode)
        top = hits[: self.settings.answer_k]
        started = time.perf_counter()
        if mode == "hybrid_rerank":
            top_score = top[0].rerank_score if top else None
            timings["judge_ms"] = 0.0
        elif not top:
            top_score = None
            timings["judge_ms"] = 0.0
        else:
            top_score = self.reranker.rerank(query, [top[0].text])[0]
            timings["judge_ms"] = _ms(started)
        if should_refuse(top_score, self.settings.refusal_min_score):
            timings["generate_ms"] = 0.0
            timings["verify_ms"] = 0.0
            return _refused(timings, top_score, hits)

        started = time.perf_counter()
        draft = generate(
            query,
            top,
            provider=self.settings.llm_provider,
            groq_api_key=self.settings.groq_api_key,
            groq_model=self.settings.groq_model,
            groq_base_url=self.settings.groq_base_url,
            ollama_base_url=self.settings.ollama_base_url,
            ollama_model=self.settings.ollama_model,
        )
        timings["generate_ms"] = _ms(started)
        return self._verify_draft(draft, timings, top_score, hits)

    def _verify_draft(
        self,
        draft: Draft,
        timings: dict[str, float],
        top_score: float | None,
        hits: list[Hit],
    ) -> AskResult:
        if draft.text.strip().lower() == REFUSAL_TEXT:
            timings["verify_ms"] = 0.0
            return _refused(
                timings, top_score, hits, generator=draft.generator, warning=draft.warning
            )
        started = time.perf_counter()
        checked = verify(
            draft.text,
            draft.citations,
            min_overlap=self.settings.citation_min_overlap,
        )
        timings["verify_ms"] = _ms(started)
        used: set[int] = set()
        for claim in checked.claims:
            if claim.supported:
                used.update(claim.citation_ns)
        citations = [citation for citation in draft.citations if citation.n in used]
        if checked.status == "unsupported" or not checked.answer.strip():
            return _refused(
                timings, top_score, hits, generator=draft.generator, warning=draft.warning
            )
        return AskResult(
            answer=checked.answer,
            refused=False,
            citations=citations,
            claims=checked.claims,
            verification_status=checked.status,
            generator=draft.generator,
            warning=draft.warning,
            timings_ms=timings,
            top_score=top_score,
            hits=hits,
        )

    def _sync_doc(self, doc_id: str) -> None:
        chunks = self.registry.chunks_for(doc_id)
        if not chunks:
            self.vectors.delete_doc(doc_id)
            return
        vectors = self.embedder.embed_passages([chunk.text for chunk in chunks])
        self.vectors.ensure_collection(len(vectors[0]))
        self.vectors.delete_doc(doc_id)
        self.vectors.upsert(chunks, vectors)
        self.registry.set_meta("embedding_model", self.settings.embedding_model)


def _content_hash(text: str, max_chars: int, overlap: int) -> str:
    payload = f"v1\n{max_chars}\n{overlap}\n{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _connect_remote(url: str) -> QdrantClient:
    last: Exception | None = None
    for _ in range(30):
        try:
            client = QdrantClient(
                url=url,
                timeout=3,
                prefer_grpc=False,
                check_compatibility=False,
            )
            client.get_collections()
            return client
        except Exception as exc:  # noqa: BLE001 - retry until Qdrant is up
            last = exc
            logger.warning("qdrant not ready at %s: %s", url, exc)
            time.sleep(0.5)
    raise RuntimeError(f"could not reach Qdrant at {url}") from last


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _refused(
    timings: dict[str, float],
    top_score: float | None,
    hits: list[Hit],
    *,
    generator: str = "extractive",
    warning: str | None = None,
) -> AskResult:
    return AskResult(
        answer=REFUSAL_TEXT,
        refused=True,
        citations=[],
        claims=[],
        verification_status="refused",
        generator=generator,
        warning=warning,
        timings_ms=timings,
        top_score=top_score,
        hits=hits,
    )
