"""Step 5 — Build, save, and load a FAISS vector index."""

from pathlib import Path

import faiss
import numpy as np


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    print(f"[faiss_index] Built index with {index.ntotal} vectors (dim={dimension})")
    return index


def save_index(index: faiss.IndexFlatL2, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_path))
    print(f"[faiss_index] Saved index -> {output_path}")


def load_index(path: str | Path) -> faiss.IndexFlatL2:
    index = faiss.read_index(str(path))
    print(f"[faiss_index] Loaded index with {index.ntotal} vectors")
    return index
