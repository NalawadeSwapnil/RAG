"""Step 4 — Generate sentence embeddings for each text chunk."""

from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


def load_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    print(f"[embedder] Loading model: {model_name}")
    return SentenceTransformer(model_name)


def generate_embeddings(model: SentenceTransformer, chunks: list[str]) -> np.ndarray:
    print(f"[embedder] Generating embeddings for {len(chunks)} chunks...")
    embeddings = model.encode(chunks, show_progress_bar=True)
    return np.array(embeddings).astype("float32")


def save_embeddings(embeddings: np.ndarray, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output_path), embeddings)
    print(f"[embedder] Saved embeddings {embeddings.shape} -> {output_path}")


def load_embeddings(path: str | Path) -> np.ndarray:
    return np.load(str(path)).astype("float32")
