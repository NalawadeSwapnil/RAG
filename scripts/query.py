"""
Interactive query — ask questions against the built index.

Usage:
    python scripts/query.py                        # uses Groq (free cloud, recommended)
    python scripts/query.py --backend ollama       # uses Ollama (local, no key needed)
    python scripts/query.py --backend claude       # uses Claude API (Anthropic)
    python scripts/query.py --search-only          # just show chunks, no LLM
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.chunking.chunker import load_chunks
from src.embeddings.embedder import load_model, load_embeddings
from src.indexing.faiss_index import load_index
from src.retrieval.searcher import search_faiss, print_results
from src.retrieval.llm_responder import ask_ollama, ask_groq, ask_claude


def main(backend: str, search_only: bool) -> None:
    # Load all artefacts once
    print("Loading index and model...")
    chunks = load_chunks(config.CHUNKS_PATH)
    embeddings = load_embeddings(config.EMBEDDINGS_PATH)
    index = load_index(config.FAISS_INDEX_PATH)
    model = load_model(config.EMBEDDING_MODEL)

    print("\nRAG system ready. Type 'quit' to exit.\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue

        # Retrieve top-k chunks
        results = search_faiss(question, model, index, chunks, top_k=config.TOP_K)
        top_chunks = [chunk for chunk, _ in results]

        if search_only:
            print_results(results, label="L2 dist")
            continue

        # Generate LLM answer
        print("\nGenerating answer...\n")
        try:
            if backend == "groq":
                # ask_groq streams tokens live — answer is printed inside the function
                ask_groq(question, top_chunks, model=config.GROQ_MODEL)
            elif backend == "claude":
                # ask_claude streams tokens live — answer is printed inside the function
                ask_claude(question, top_chunks, model=config.CLAUDE_MODEL)
            else:
                answer = ask_ollama(question, top_chunks, model=config.OLLAMA_MODEL)
                print(f"Answer:\n{answer}")
        except Exception as e:
            print(f"\n[LLM error] {e}")
            print("Falling back to raw chunk results:")
            print_results(results, label="L2 dist")
            continue

        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query the RAG system")
    parser.add_argument(
        "--backend",
        choices=["groq", "ollama", "claude"],
        default="groq",             # Groq is the default — free, fast, no GPU needed
        help="LLM backend to use for answering",
    )
    parser.add_argument(
        "--search-only",
        action="store_true",
        help="Only show retrieved chunks, skip LLM answer",
    )
    args = parser.parse_args()
    main(args.backend, args.search_only)
