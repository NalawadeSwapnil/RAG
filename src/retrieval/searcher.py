"""Step 6 — Retrieve the most relevant chunks for a user query."""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, util


def search_faiss(
    query: str,
    model: SentenceTransformer,
    index: faiss.IndexFlatL2,
    chunks: list[str],
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Return top_k (chunk, L2-distance) pairs using FAISS."""
    query_vec = model.encode([query]).astype("float32")
    distances, indices = index.search(query_vec, top_k)
    return [(chunks[i], float(distances[0][rank])) for rank, i in enumerate(indices[0])]


def search_cosine(
    query: str,
    model: SentenceTransformer,
    embeddings: np.ndarray,
    chunks: list[str],
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Return top_k (chunk, cosine-score) pairs using cosine similarity."""
    query_vec = model.encode(query)
    scores = util.cos_sim(query_vec, embeddings)[0]
    top_indices = np.argsort(-scores)[:top_k]
    return [(chunks[i], float(scores[i])) for i in top_indices]


def print_results(results: list[tuple[str, float]], label: str = "score") -> None:
    print(f"\n{'='*60}")
    for rank, (chunk, score) in enumerate(results, 1):
        print(f"\n[{rank}] {label}={score:.4f}\n{chunk[:400]}...")
    print("=" * 60)
