"""Sentence-aware chunking with overlap."""
import re


def chunk_text(text: str, size: int = 500, overlap: int = 80) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    chunks, current = [], ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and len(current) + len(sentence) + 1 > size:
            chunks.append(current)
            # carry the tail of the previous chunk forward as overlap
            current = current[-overlap:].split(" ", 1)[-1] if overlap else ""
        current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks
