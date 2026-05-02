# RAG — Retrieval-Augmented Generation for University Handbooks

Ask natural-language questions against any PDF using local embeddings (SentenceTransformers + FAISS) and an LLM backend (Claude API **or** Ollama locally).

## Project structure

```
RAG/
├── config.py                  # Central settings (paths, model names, chunk sizes)
├── requirements.txt
├── .env.example               # Copy to .env and add your Anthropic API key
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
│       └── llm_responder.py   # Step 7: Generate answer via Claude or Ollama
│
├── scripts/
│   ├── build_index.py         # Run once to process PDF and build the index
│   └── query.py               # Interactive CLI to ask questions
│
└── notebooks/
    └── RAG_exploration.ipynb  # Original exploratory notebook
```

## LLM backends

| Backend | Cost | Setup | Highlights |
|---|---|---|---|
| **Claude** (default) | Free tier available | API key from console.anthropic.com | Streams live, prompt caching, best answers |
| **Ollama** | Free | Install app + pull model | Works offline, no API key |

### Option A — Claude via Anthropic API (recommended)

```bash
# 1. Sign up at https://console.anthropic.com  (free tier available)
# 2. Create an API key — no credit card required for the free tier
# 3. Add it to your .env file:
cp .env.example .env
# Edit .env: ANTHROPIC_API_KEY=your-key-here

pip install anthropic
```

Claude **streams** its answer token-by-token so you see it typing in real time. The system prompt is **automatically cached** after the first query, so repeat questions cost ~90% less.

### Option B — Ollama (local, no internet needed)

```bash
# Install from https://ollama.com, then pull a model:
ollama pull llama3        # best quality
ollama pull phi3          # smaller & faster
ollama pull gemma2:2b     # lightest option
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
python scripts/query.py                    # Claude (default)
python scripts/query.py --backend ollama   # Ollama local
python scripts/query.py --search-only      # Raw chunks only, no LLM
```

## Configuration

All tunable settings live in [`config.py`](config.py):

| Setting | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 1000 | Words per chunk |
| `CHUNK_OVERLAP` | 100 | Overlap between consecutive chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer model |
| `TOP_K` | 3 | Number of chunks to retrieve |
| `CLAUDE_MODEL` | `claude-haiku-4-5` | Fast & cheap for Q&A; upgrade to `claude-sonnet-4-6` or `claude-opus-4-7` for harder questions |
| `OLLAMA_MODEL` | `llama3` | Local model name |

## Requirements

- Python 3.10+
- For Claude: free API key from [console.anthropic.com](https://console.anthropic.com) added to `.env`
- For Ollama: [Ollama](https://ollama.com/) installed with at least one model pulled
