"""Cross-encoder rerank. Scores are the model's raw logits.

ms-marco MiniLM is a small CPU model. On a quick probe, a passage that
answered the question scored about +8 and an unrelated passage scored about
-11. Do not treat the score as a probability.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("sourcebound.rerank")


class Reranker:
    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        logger.info("loading rerank model %s", model_name)
        self.model_name = model_name
        self.model = TextCrossEncoder(model_name)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(score) for score in self.model.rerank(query, texts)]
