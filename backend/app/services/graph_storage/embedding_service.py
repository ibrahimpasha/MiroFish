"""
Embedding service — calls LM Studio OpenAI-compatible endpoint.
"""

import math
from typing import Optional

import httpx

from ...config import Config
from ...utils.logger import get_logger

logger = get_logger("graph_storage.embedding")


class EmbeddingService:
    """Generate embeddings via a local LM Studio endpoint."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.base_url = (base_url or Config.EMBEDDING_BASE_URL).rstrip("/")
        self.model_name = model_name or Config.EMBEDDING_MODEL
        self._client = httpx.Client(timeout=30.0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        """Return embedding vector for a single text string."""
        vectors = self._call_api([text])
        return vectors[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a batch of texts."""
        if not texts:
            return []
        return self._call_api(texts)

    @staticmethod
    def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        dot = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call_api(self, texts: list[str]) -> list[list[float]]:
        url = f"{self.base_url}/embeddings"
        payload = {"input": texts, "model": self.model_name}
        try:
            resp = self._client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            # OpenAI format: data[].embedding
            sorted_items = sorted(data["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in sorted_items]
        except Exception:
            logger.exception("Embedding API call failed (%s)", url)
            raise
