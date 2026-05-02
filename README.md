# RAG — Retrieval-Augmented Generation for University Handbooks

Ask natural-language questions against any PDF using local embeddings (SentenceTransformers + FAISS) and an LLM backend (Ollama / OpenAI).

## Project structure

```
RAG/
├── config.py                  # Central settings (paths, model names, chunk sizes)
├── requirements.txt
├── .env.example               # Copy to .env and add your API key
│
├── data/
│   ├── raw/                   # Place your PDF files here
│   └── processed/             # Auto-generated — text, chunks, embeddings, index
│
├── src/
│   ├── ingestion/
│   │   ├── pdf_extractor.py   # Step 1: PDF → raw text
│   │   └── text_cleaner.py    # Step 2: Clean & normalise text
│   ├── chunking/
│   │   └── chunker.py         # Step 3: Split text into overlapping chunks
│   ├── embeddings/
│   │   └── embedder.py        # Step 4: Generate sentence embeddings
│   ├── indexing/
│   │   └── faiss_index.py     # Step 5: Build and persist FAISS index
│   └── retrieval/
│       ├── searcher.py        # Step 6: Query the index (FAISS / cosine)
│       └── llm_responder.py   # Step 7: Generate answer via Ollama or OpenAI
│
├── scripts/
│   ├── build_index.py         # Run once to process PDF and build the index
│   └── query.py               # Interactive CLI to ask questions
│
└── notebooks/
    └── RAG_exploration.ipynb  # Original exploratory notebook
```

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up your API key (only needed for --backend openai)
cp .env.example .env
# Edit .env and paste your OpenAI key

# 3. Place your PDF in data/raw/
cp path/to/your-handbook.pdf data/raw/

# 4. Build the index (run once per PDF)
python scripts/build_index.py --pdf data/raw/ug-handbook.pdf

# 5. Ask questions
python scripts/query.py                   # Ollama / LLaMA3 (local)
python scripts/query.py --backend openai  # OpenAI GPT
python scripts/query.py --search-only     # Raw chunks, no LLM
```

## Configuration

All tunable settings live in [`config.py`](config.py):

| Setting | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 1000 | Words per chunk |
| `CHUNK_OVERLAP` | 100 | Overlap between consecutive chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer model |
| `TOP_K` | 3 | Number of chunks to retrieve |
| `OLLAMA_MODEL` | `llama3` | Local LLM via Ollama |
| `OPENAI_MODEL` | `gpt-3.5-turbo` | Cloud LLM |

## Requirements

- Python 3.10+
- For local LLM: [Ollama](https://ollama.com/) with `llama3` pulled (`ollama pull llama3`)
- For cloud LLM: OpenAI API key in `.env`
