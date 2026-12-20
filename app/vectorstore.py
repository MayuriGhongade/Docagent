"""Tiny persistent FAISS vector store (inner product on normalised vectors = cosine)."""
import json
from dataclasses import dataclass, asdict

import faiss
import numpy as np

from . import config
from .embeddings import get_embedder


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


class VectorStore:
    def __init__(self, store_dir=None, embedder=None):
        self.dir = store_dir or config.STORE_DIR
        self.embedder = embedder or get_embedder()
        self.chunks: list[Chunk] = []
        self.index = faiss.IndexFlatIP(self.embedder.dim)

    def add(self, texts: list[str], source: str) -> int:
        if not texts:
            return 0
        start = len(self.chunks)
        self.index.add(self.embedder.encode(texts))
        self.chunks += [Chunk(t, source, start + i) for i, t in enumerate(texts)]
        return len(texts)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        scores, ids = self.index.search(self.embedder.encode([query]), min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.dir / "index.faiss"))
        (self.dir / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))

    @classmethod
    def load(cls, store_dir=None, embedder=None) -> "VectorStore":
        vs = cls(store_dir, embedder)
        if (vs.dir / "index.faiss").exists():
            vs.index = faiss.read_index(str(vs.dir / "index.faiss"))
            vs.chunks = [Chunk(**c) for c in json.loads((vs.dir / "chunks.json").read_text())]
        return vs
