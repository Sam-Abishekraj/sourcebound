from pathlib import Path

from qdrant_client import QdrantClient

from sourcebound.config import Settings
from sourcebound.pipeline import Engine
from sourcebound.refusal import REFUSAL_TEXT
from tests.fakes import FakeEmbedder, FakeReranker

BODY = "Alpha unique zebra clause is the only rule that matters here for the test."


def _engine(tmp_path: Path) -> Engine:
    settings = Settings(
        data_dir=str(tmp_path / "data"),
        qdrant_path="",
        qdrant_url="http://127.0.0.1:9",
        ingest_on_start=False,
        refusal_min_score=-1,
        citation_min_overlap=0.6,
        llm_provider="extractive",
    )
    client = QdrantClient(":memory:")
    return Engine(settings, client=client, embedder=FakeEmbedder(), reranker=FakeReranker())


def _write(path: Path, text: str) -> None:
    path.write_text(f"# Policy\n\n{text}\n", encoding="utf-8")


def test_ingest_is_idempotent_and_update_replaces_chunks(tmp_path: Path):
    engine = _engine(tmp_path)
    path = tmp_path / "policy.md"
    _write(path, BODY)
    created = engine.ingest_path(path)
    assert created.status == "created"
    assert created.chunks >= 1
    original_ids = set(engine.registry.chunk_ids())
    assert set(engine.vectors.chunk_ids()) == original_ids

    again = engine.ingest_path(path)
    assert again.status == "unchanged"
    assert set(engine.registry.chunk_ids()) == original_ids

    _write(path, "Beta unique yak clause replaced the previous rule in this document.")
    updated = engine.ingest_path(path)
    assert updated.status == "updated"
    new_ids = set(engine.registry.chunk_ids())
    assert original_ids.isdisjoint(new_ids)
    assert set(engine.vectors.chunk_ids()) == new_ids
    stored = " ".join(chunk.text for chunk in engine.registry.all_chunks())
    assert "zebra" not in stored
    assert "yak" in stored
    engine.close()


def test_delete_removes_sqlite_and_vectors(tmp_path: Path):
    engine = _engine(tmp_path)
    path = tmp_path / "policy.md"
    _write(path, BODY)
    engine.ingest_path(path)
    assert engine.delete("policy")
    assert engine.registry.chunk_ids() == []
    assert engine.vectors.chunk_ids() == []
    assert engine.delete("policy") is False
    engine.close()


def test_reconcile_rebuilds_qdrant_from_sqlite(tmp_path: Path):
    engine = _engine(tmp_path)
    path = tmp_path / "policy.md"
    _write(path, BODY)
    engine.ingest_path(path)
    expected = set(engine.registry.chunk_ids())
    engine.vectors.delete_doc("policy")
    assert engine.vectors.chunk_ids() == []
    engine.registry.set_meta("embedding_model", "wrong-model")
    engine.reconcile()
    assert set(engine.vectors.chunk_ids()) == expected
    engine.close()


def test_ask_quotes_a_supported_sentence(tmp_path: Path):
    engine = _engine(tmp_path)
    path = tmp_path / "policy.md"
    _write(path, BODY)
    engine.ingest_path(path)
    result = engine.ask("alpha unique zebra")
    assert result.refused is False
    assert "[1]" in result.answer
    assert result.verification_status == "verified"
    assert result.citations[0].doc_id == "policy"
    engine.close()


def test_ask_refuses_below_the_score_threshold(tmp_path: Path):
    engine = _engine(tmp_path)
    engine.settings.refusal_min_score = 100
    path = tmp_path / "policy.md"
    _write(path, BODY)
    engine.ingest_path(path)
    result = engine.ask("alpha unique zebra")
    assert result.refused is True
    assert result.answer == REFUSAL_TEXT
    assert result.citations == []
    engine.close()


def test_ask_refuses_when_verification_rejects_every_sentence(tmp_path: Path):
    engine = _engine(tmp_path)
    engine.settings.citation_min_overlap = 2.0
    path = tmp_path / "policy.md"
    _write(path, BODY)
    engine.ingest_path(path)
    result = engine.ask("alpha unique zebra")
    assert result.refused is True
    assert result.answer == REFUSAL_TEXT
    engine.close()


def test_unsupported_suffix_is_rejected(tmp_path: Path):
    engine = _engine(tmp_path)
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")
    try:
        engine.ingest_path(path)
    except ValueError as exc:
        assert "unsupported" in str(exc)
    else:
        raise AssertionError("expected ValueError")
    engine.close()
