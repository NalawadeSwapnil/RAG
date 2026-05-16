"""Step 4 — Generate sentence embeddings for each text chunk."""

import os
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# Disable SSL verification for HuggingFace hub requests (Windows corporate cert issue)
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")

# Use the locally cached model — avoids any network call on startup
_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
_MODEL_SNAPSHOT = (
    _HF_CACHE
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
    / "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
)


def load_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    print(f"[embedder] Loading model: {model_name}")
    # Load from local cache if available — faster and works offline
    model_path = str(_MODEL_SNAPSHOT) if _MODEL_SNAPSHOT.exists() else model_name
    return SentenceTransformer(model_path, local_files_only=_MODEL_SNAPSHOT.exists())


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
