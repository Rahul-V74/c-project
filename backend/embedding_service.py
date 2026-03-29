import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("microvectordb.embedding")


class EmbeddingService:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        logger.info("Loading sentence transformer model=%s", model_name)
        self._model = SentenceTransformer(model_name)

    def embed(self, text: str) -> List[float]:
        logger.info("Embedding single query with %s characters", len(text))
        vector = self._model.encode(text, convert_to_numpy=True)
        return vector.astype("float32").tolist()

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        logger.info("Embedding batch with %s texts", len(texts))
        vectors = self._model.encode(texts, convert_to_numpy=True)
        return vectors.astype("float32", copy=False)
