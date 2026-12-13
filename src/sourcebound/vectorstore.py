"""Qdrant collection for dense vectors.

Point ids are UUIDs derived from the chunk id, so re-ingesting the same chunk
overwrites it. Payload carries the text so a search hit can be shown without
another lookup, but SQLite remains the source of truth and can rebuild this
collection.
"""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from sourcebound.types import Chunk

_NAMESPACE = uuid.UUID("c0ffee00-0000-4000-8000-000000000001")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    def exists(self) -> bool:
        names = {item.name for item in self.client.get_collections().collections}
        return self.collection in names

    def vector_size(self) -> int | None:
        if not self.exists():
            return None
        params = self.client.get_collection(self.collection).config.params.vectors
        if hasattr(params, "size"):
            return int(params.size)
        if isinstance(params, dict) and params:
            first = next(iter(params.values()))
            return int(first.size)
        return None

    def ensure_collection(self, dim: int) -> None:
        current = self.vector_size()
        if current == dim:
            return
        if current is not None:
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length")
        if not chunks:
            return
        points = [
            PointStruct(
                id=point_id(chunk.chunk_id),
                vector=[float(value) for value in vector],
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "source": chunk.source,
                    "text": chunk.text,
                    "chunk_index": chunk.index,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, vector: list[float], limit: int) -> list[tuple[str, float]]:
        if not self.exists() or limit < 1:
            return []
        response = self.client.query_points(
            collection_name=self.collection,
            query=[float(value) for value in vector],
            limit=limit,
            with_payload=True,
        )
        hits: list[tuple[str, float]] = []
        for point in response.points:
            payload = point.payload or {}
            chunk_id = payload.get("chunk_id")
            if isinstance(chunk_id, str):
                hits.append((chunk_id, float(point.score)))
        return hits

    def delete_doc(self, doc_id: str) -> None:
        if not self.exists():
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )

    def chunk_ids(self) -> list[str]:
        if not self.exists():
            return []
        found: list[str] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=["chunk_id"],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                chunk_id = payload.get("chunk_id")
                if isinstance(chunk_id, str):
                    found.append(chunk_id)
            if offset is None:
                break
        return found
