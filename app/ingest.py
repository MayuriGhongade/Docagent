"""Ingest files: load -> chunk -> embed -> store. CLI: python -m app.ingest data/sample_docs"""
import sys
from pathlib import Path

from . import config
from .chunking import chunk_text
from .loaders import load_text
from .vectorstore import VectorStore


def ingest_file(store: VectorStore, path: str | Path) -> int:
    path = Path(path)
    chunks = chunk_text(load_text(path), config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    return store.add(chunks, source=path.name)


def ingest_dir(store: VectorStore, folder: str | Path) -> dict[str, int]:
    out = {}
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() in {".pdf", ".txt", ".md"}:
            out[p.name] = ingest_file(store, p)
    return out


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/sample_docs"
    vs = VectorStore()
    print(ingest_dir(vs, folder))
    vs.save()
    print("Saved to", vs.dir)
