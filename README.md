# RAG — Retrieval-Augmented Generation for University Handbooks

Ask natural-language questions against any PDF using local embeddings (SentenceTransformers + FAISS) and an LLM backend (Ollama locally **or** Groq cloud — both free).

## Project structure

```
RAG/
├── config.py                  # Central settings (paths, model names, chunk sizes)
├── requirements.txt
├── .env.example               # Copy to .env and add your Groq key (optional)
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
│       └── llm_responder.py   # Step 7: Generate answer via Ollama or Groq
│
├── scripts/
│   ├── build_index.py         # Run once to process PDF and build the index
│   └── query.py               # Interactive CLI to ask questions
│
└── notebooks/
    └── RAG_exploration.ipynb  # Original exploratory notebook
```

## LLM backends

| Backend | Cost | Setup | Speed |
|---|---|---|---|
| **Ollama** (default) | Free | Install app + pull model | Depends on your GPU/CPU |
| **Groq** | Free tier | Get API key (no card) | Very fast (cloud) |

### Option A — Ollama (local, no internet needed)
```bash
# Install from https://ollama.com, then pull a model:
ollama pull llama3        # best quality
ollama pull phi3          # smaller & faster
ollama pull gemma2:2b     # lightest option
```

### Option B — Groq (free cloud API, easiest to start)
```bash
# 1. Sign up at https://console.groq.com  (free, no credit card)
# 2. Create an API key
# 3. Add it to your .env file:
cp .env.example .env
# Edit .env: GROQ_API_KEY=your-key-here
```

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your PDF in data/raw/
cp path/to/your-handbook.pdf data/raw/

# 3. Build the index (run once per PDF)
python scripts/build_index.py --pdf data/raw/ug-handbook.pdf

# 4. Ask questions
python scripts/query.py                  # Ollama (local, default)
python scripts/query.py --backend groq   # Groq cloud API
python scripts/query.py --search-only    # Raw chunks only, no LLM
```

## Configuration

All tunable settings live in [`config.py`](config.py):

| Setting | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 1000 | Words per chunk |
| `CHUNK_OVERLAP` | 100 | Overlap between consecutive chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer model |
| `TOP_K` | 3 | Number of chunks to retrieve |
| `OLLAMA_MODEL` | `llama3` | Local model name |
| `GROQ_MODEL` | `llama3-8b-8192` | Groq model (also: `mixtral-8x7b-32768`, `gemma2-9b-it`) |

## Requirements

- Python 3.10+
- For Ollama: [Ollama](https://ollama.com/) installed with at least one model pulled
- For Groq: free API key from [console.groq.com](https://console.groq.com) added to `.env`
