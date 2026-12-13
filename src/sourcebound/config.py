"""Runtime settings. Everything that changes between a laptop and Compose is an env var."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    qdrant_path: str = ""
    qdrant_collection: str = "sourcebound"
    data_dir: str = "data"
    corpus_dir: str = "corpus"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    llm_provider: str = "extractive"
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    chunk_max_chars: int = 800
    chunk_overlap_chars: int = 120
    candidate_k: int = 20
    answer_k: int = 5
    rrf_k: int = 60
    # Cross-encoder logit. On eval/questions.json, -4 sits in the gap between
    # the weakest answer we still keep and the unrelated questions scored
    # clearly low. See the README.
    refusal_min_score: float = -4.0
    citation_min_overlap: float = 0.6
    host: str = "0.0.0.0"
    port: int = 8000
    ingest_on_start: bool = False

    def data_path(self) -> Path:
        return Path(self.data_dir)

    def corpus_path(self) -> Path:
        path = Path(self.corpus_dir)
        if path.is_dir():
            return path
        fallback = repo_root() / self.corpus_dir
        if fallback.is_dir():
            return fallback
        return path

    def web_path(self) -> Path:
        path = repo_root() / "web"
        if path.is_dir():
            return path
        return Path("web")
