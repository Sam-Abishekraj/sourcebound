from pathlib import Path

from fastapi.testclient import TestClient

from sourcebound.api import app


def test_health_page_and_rejected_upload(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("INGEST_ON_START", "false")
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["documents"] == 0
        assert health.json()["refusal_text"] == "not found in the docs"
        page = client.get("/")
        assert page.status_code == 200
        assert "Sourcebound" in page.text
        rejected = client.post(
            "/api/ingest",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert rejected.status_code == 400
        missing = client.delete("/api/documents/missing")
        assert missing.status_code == 404
