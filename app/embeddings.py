"""Embedding backends. Both return L2-normalised float32 vectors."""
import numpy as np

from . import config


class HashEmbedder:
    """Offline, no-download embeddings (hashed word 1-2 grams). Good for demos/tests."""

    dim = 2048

    def __init__(self):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.vec = HashingVectorizer(
            n_features=self.dim, alternate_sign=False, ngram_range=(1, 2),
            norm="l2", stop_words="english",
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vec.transform(texts).toarray().astype("float32")


class STEmbedder:
    """Semantic embeddings via sentence-transformers (downloads the model once)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True).astype("float32")


def get_embedder():
    if config.EMBEDDING_BACKEND == "st":
        return STEmbedder(config.ST_MODEL)
    return HashEmbedder()
