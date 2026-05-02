"""
Build pipeline — run this once to process a PDF and build the vector index.

Usage:
    python scripts/build_index.py --pdf data/raw/ug-handbook.pdf
"""

import argparse
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.ingestion.pdf_extractor import extract_text_from_pdf, save_text
from src.ingestion.text_cleaner import clean_text
from src.chunking.chunker import create_chunks, save_chunks
from src.embeddings.embedder import load_model, generate_embeddings, save_embeddings
from src.indexing.faiss_index import build_index, save_index


def main(pdf_path: str) -> None:
    # Step 1 — Extract text from PDF
    print("\n--- Step 1: Extracting text from PDF ---")
    raw_text = extract_text_from_pdf(pdf_path)
    save_text(raw_text, config.CLEANED_TEXT_PATH)

    # Step 2 — Clean the text
    print("\n--- Step 2: Cleaning text ---")
    cleaned = clean_text(raw_text)
    print(f"Text length after cleaning: {len(cleaned.split())} words")

    # Step 3 — Chunk the text
    print("\n--- Step 3: Chunking text ---")
    chunks = create_chunks(cleaned, chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP)
    save_chunks(chunks, config.CHUNKS_PATH)

    # Step 4 — Generate embeddings
    print("\n--- Step 4: Generating embeddings ---")
    model = load_model(config.EMBEDDING_MODEL)
    embeddings = generate_embeddings(model, chunks)
    save_embeddings(embeddings, config.EMBEDDINGS_PATH)

    # Step 5 — Build FAISS index
    print("\n--- Step 5: Building FAISS index ---")
    index = build_index(embeddings)
    save_index(index, config.FAISS_INDEX_PATH)

    print("\nBuild complete. Run scripts/query.py to ask questions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build RAG index from a PDF")
    parser.add_argument(
        "--pdf",
        default=str(config.DATA_RAW_DIR / "ug-handbook.pdf"),
        help="Path to the PDF file",
    )
    args = parser.parse_args()
    main(args.pdf)
