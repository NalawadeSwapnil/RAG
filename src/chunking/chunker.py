"""Step 3 — Split cleaned text into overlapping word chunks."""

import json
from pathlib import Path


def create_chunks(text: str, chunk_size: int = 1000, overlap: int = 100) -> list[str]:
    """
    Split *text* into word-based chunks of *chunk_size* words,
    with *overlap* words carried over from the previous chunk.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def save_chunks(chunks: list[str], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    print(f"[chunker] Saved {len(chunks)} chunks -> {output_path}")


def load_chunks(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
