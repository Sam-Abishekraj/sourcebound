"""SQLite is the source of truth for chunk text and content hashes.

Qdrant can be rebuilt from this file. The BM25 index is always built from it,
so a delete cannot leave a stale sparse hit behind.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from sourcebound.types import Chunk, DocumentRecord


class Registry:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                doc_format TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                section TEXT NOT NULL,
                text TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if row is None:
                return None
            count = self._conn.execute(
                "SELECT COUNT(*) AS n FROM chunks WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()["n"]
        return _record(row, count)

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT d.*, COUNT(c.chunk_id) AS n
                FROM documents d
                LEFT JOIN chunks c ON c.doc_id = d.doc_id
                GROUP BY d.doc_id
                ORDER BY d.doc_id
                """
            ).fetchall()
        return [_record(row, row["n"]) for row in rows]

    def replace_document(
        self,
        *,
        doc_id: str,
        title: str,
        source: str,
        doc_format: str,
        content_hash: str,
        updated_at: str,
        chunks: list[Chunk],
    ) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                self._conn.execute(
                    """
                    INSERT INTO documents
                        (doc_id, title, source, doc_format, content_hash, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (doc_id, title, source, doc_format, content_hash, updated_at),
                )
                self._conn.executemany(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, chunk_index, section, text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (chunk.chunk_id, chunk.doc_id, chunk.index, chunk.section, chunk.text)
                        for chunk in chunks
                    ],
                )

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.chunk_index, c.section, c.text,
                       d.title, d.source, d.doc_format
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                ORDER BY c.doc_id, c.chunk_index
                """
            ).fetchall()
        return [_chunk(row) for row in rows]

    def chunks_for(self, doc_id: str) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.chunk_index, c.section, c.text,
                       d.title, d.source, d.doc_format
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.doc_id = ?
                ORDER BY c.chunk_index
                """,
                (doc_id,),
            ).fetchall()
        return [_chunk(row) for row in rows]

    def chunk_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id").fetchall()
        return [row["chunk_id"] for row in rows]

    def chunk_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"])

    def document_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"])

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )


def _record(row: sqlite3.Row, count: int) -> DocumentRecord:
    return DocumentRecord(
        doc_id=row["doc_id"],
        title=row["title"],
        source=row["source"],
        doc_format=row["doc_format"],
        content_hash=row["content_hash"],
        updated_at=row["updated_at"],
        chunk_count=int(count),
    )


def _chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        title=row["title"],
        source=row["source"],
        doc_format=row["doc_format"],
        section=row["section"],
        index=row["chunk_index"],
        text=row["text"],
    )
