"""Dense embeddings via ONNX (fastembed), not PyTorch.

bge-small-en-v1.5 is 384 dimensions and about 70 MB. ONNX keeps the API
process well under the 8 GB budget once Qdrant is added. Queries go through
`query_embed` and passages through `passage_embed`, so a model that wants a
query prefix can apply it without the rest of the code knowing.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("sourcebound.embeddings")


class Embedder:
    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        logger.info("loading embedding model %s", model_name)
        self.model_name = model_name
        self.model = TextEmbedding(model_name)
        self.dim = int(self.model.embedding_size)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vector.tolist() for vector in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        vectors = list(self.model.query_embed([text]))
        return vectors[0].tolist()
