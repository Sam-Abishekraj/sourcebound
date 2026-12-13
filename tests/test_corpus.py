"""The labelled questions have to point at text the loaders and chunker actually keep."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from sourcebound.chunking import chunk_document
from sourcebound.config import Settings
from sourcebound.loaders import SUPPORTED_SUFFIXES, load_path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"
QUESTIONS = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]


def _squash(text: str) -> str:
    return " ".join(text.split())


def _loaded():
    found = {}
    for path in sorted(CORPUS.iterdir()):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        found[path.stem] = load_path(path)
    return found


def test_question_set_shape():
    assert 40 <= len(QUESTIONS) <= 60
    ids = [item["id"] for item in QUESTIONS]
    assert len(ids) == len(set(ids))
    assert sum(1 for item in QUESTIONS if not item["answerable"]) >= 8


def test_gold_span_is_in_exactly_one_document_and_survives_chunking():
    loaded = _loaded()
    settings = Settings()
    for item in QUESTIONS:
        if not item["answerable"]:
            assert "gold" not in item
            continue
        needle = _squash(item["gold"]["contains"])
        hits = [
            doc_id
            for doc_id, document in loaded.items()
            if needle in _squash(document.canonical_text())
        ]
        assert hits == [item["gold"]["doc_id"]], (item["id"], hits)
        document = loaded[item["gold"]["doc_id"]]
        chunks = chunk_document(
            document,
            doc_id=item["gold"]["doc_id"],
            source=f"{item['gold']['doc_id']}.md",
            doc_format="md",
            max_chars=settings.chunk_max_chars,
            overlap=settings.chunk_overlap_chars,
        )
        assert any(needle in _squash(chunk.text) for chunk in chunks), item["id"]


def test_sample_handbook_covers_every_format_and_splits_the_long_section():
    loaded = _loaded()
    suffixes = {path.suffix.lower() for path in CORPUS.iterdir() if path.is_file()}
    assert {".md", ".html", ".docx", ".pdf"} <= suffixes
    assert len(loaded) >= 10
    settings = Settings()
    incident = loaded["incident-response"]
    chunks = chunk_document(
        incident,
        doc_id="incident-response",
        source="incident-response.md",
        doc_format="md",
        max_chars=settings.chunk_max_chars,
        overlap=settings.chunk_overlap_chars,
    )
    counts = Counter(chunk.section for chunk in chunks)
    assert any(count > 1 for count in counts.values())
