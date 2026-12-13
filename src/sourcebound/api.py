"""HTTP API and the small browser UI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sourcebound.config import Settings
from sourcebound.loaders import SUPPORTED_SUFFIXES
from sourcebound.pipeline import Engine
from sourcebound.refusal import REFUSAL_TEXT

logger = logging.getLogger("sourcebound.api")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class AskRequest(BaseModel):
    query: str = Field(min_length=1)


class IngestResponse(BaseModel):
    doc_id: str
    status: str
    chunks: int
    content_hash: str


class DocumentResponse(BaseModel):
    doc_id: str
    title: str
    source: str
    doc_format: str
    chunks: int
    content_hash: str
    updated_at: str


class HitResponse(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    dense_score: float | None
    bm25_score: float | None
    rrf_score: float | None
    rerank_score: float | None


class SearchResponse(BaseModel):
    query: str
    results: list[HitResponse]
    timing_ms: dict[str, float]


class CitationResponse(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str


class AskResponse(BaseModel):
    query: str
    answer: str
    refused: bool
    citations: list[CitationResponse]
    verification: dict
    generator: str
    warning: str | None
    timing_ms: dict[str, float]
    top_score: float | None


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = settings or Settings()
        engine = Engine(cfg)
        engine.startup()
        app.state.engine = engine
        app.state.settings = cfg
        yield
        engine.close()

    app = FastAPI(
        title="Sourcebound",
        version="0.1.0",
        description="Hybrid search over internal documents, with checked citations.",
        lifespan=lifespan,
    )

    @app.get("/api/health")
    def health() -> dict:
        engine: Engine = app.state.engine
        cfg: Settings = app.state.settings
        return {
            "status": "ok",
            "documents": engine.registry.document_count(),
            "chunks": engine.registry.chunk_count(),
            "llm_provider": cfg.llm_provider,
            "refusal_text": REFUSAL_TEXT,
        }

    @app.get("/api/documents", response_model=list[DocumentResponse])
    def documents() -> list[DocumentResponse]:
        engine: Engine = app.state.engine
        return [
            DocumentResponse(
                doc_id=record.doc_id,
                title=record.title,
                source=record.source,
                doc_format=record.doc_format,
                chunks=record.chunk_count,
                content_hash=record.content_hash,
                updated_at=record.updated_at,
            )
            for record in engine.registry.list_documents()
        ]

    @app.post("/api/ingest", response_model=IngestResponse)
    async def ingest(file: UploadFile = File(...)) -> IngestResponse:
        engine: Engine = app.state.engine
        filename = Path(file.filename or "").name
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise HTTPException(status_code=400, detail=f"unsupported file type; use {allowed}")
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="empty file")
        dest_dir = engine.settings.data_path() / "uploads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / filename
        dest.write_bytes(content)
        try:
            result = engine.ingest_path(dest)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return IngestResponse(
            doc_id=result.doc_id,
            status=result.status,
            chunks=result.chunks,
            content_hash=result.content_hash,
        )

    @app.post("/api/ingest/corpus", response_model=list[IngestResponse])
    def ingest_corpus() -> list[IngestResponse]:
        engine: Engine = app.state.engine
        corpus = engine.settings.corpus_path()
        if not corpus.is_dir():
            raise HTTPException(status_code=400, detail=f"corpus directory not found: {corpus}")
        results = engine.ingest_dir(corpus)
        return [
            IngestResponse(
                doc_id=item.doc_id,
                status=item.status,
                chunks=item.chunks,
                content_hash=item.content_hash,
            )
            for item in results
        ]

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict:
        engine: Engine = app.state.engine
        if not engine.delete(doc_id):
            raise HTTPException(status_code=404, detail="document not found")
        return {"doc_id": doc_id, "deleted": True}

    @app.post("/api/search", response_model=SearchResponse)
    def search(body: SearchRequest) -> SearchResponse:
        engine: Engine = app.state.engine
        hits, timing = engine.retrieve(body.query, mode="hybrid_rerank")
        results = [
            HitResponse(
                rank=index,
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                title=hit.title,
                section=hit.section,
                text=hit.text,
                dense_score=_round(hit.dense_score),
                bm25_score=_round(hit.bm25_score),
                rrf_score=_round(hit.rrf_score),
                rerank_score=_round(hit.rerank_score),
            )
            for index, hit in enumerate(hits[: body.top_k], start=1)
        ]
        return SearchResponse(query=body.query, results=results, timing_ms=_round_timing(timing))

    @app.post("/api/ask", response_model=AskResponse)
    def ask(body: AskRequest) -> AskResponse:
        engine: Engine = app.state.engine
        result = engine.ask(body.query, mode="hybrid_rerank")
        return AskResponse(
            query=body.query,
            answer=result.answer,
            refused=result.refused,
            citations=[
                CitationResponse(
                    n=item.n,
                    chunk_id=item.chunk_id,
                    doc_id=item.doc_id,
                    title=item.title,
                    section=item.section,
                    text=item.text,
                )
                for item in result.citations
            ],
            verification={
                "status": result.verification_status,
                "claims": [
                    {
                        "sentence": claim.sentence,
                        "citations": claim.citation_ns,
                        "supported": claim.supported,
                        "score": round(claim.score, 4),
                    }
                    for claim in result.claims
                ],
            },
            generator=result.generator,
            warning=result.warning,
            timing_ms=_round_timing(result.timings_ms),
            top_score=_round(result.top_score),
        )

    web = (settings or Settings()).web_path()
    if not web.is_dir():
        logger.warning("web directory missing: %s", web)
    else:
        app.mount("/static", StaticFiles(directory=web), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(web / "index.html")

    return app


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 4)


def _round_timing(timing: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 1) for key, value in timing.items()}


app = create_app()


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    settings = Settings()
    uvicorn.run(
        "sourcebound.api:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )

