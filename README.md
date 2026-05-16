# RAG — Handbook Question Answering System

Ask questions about any university PDF handbook in plain English.  
Uses **SentenceTransformers + FAISS** for retrieval and **Groq (free)** or **Claude (Anthropic)** for answers.

---

## How it works

```
Your PDF  ->  Extract text  ->  Clean  ->  Chunk  ->  Embed  ->  FAISS Index
                                                                       |
Your question  ->  Embed question  ->  Search index  ->  Top chunks  ->  LLM  ->  Answer
```

---

## Project structure

```
RAG/
|- .env                        <- your API keys live here (never shared)
|- .env.example                <- template showing what .env should look like
|- config.py                   <- all settings in one place
|- requirements.txt
|
|- data/
|   |- raw/                    <- put your PDF files here
|   +- processed/              <- auto-generated (chunks, embeddings, index)
|
|- src/
|   |- ingestion/
|   |   |- pdf_extractor.py    -- Step 1 : PDF  -> plain text
|   |   +- text_cleaner.py     -- Step 2 : remove noise / normalise
|   |- chunking/
|   |   +- chunker.py          -- Step 3 : split text into overlapping chunks
|   |- embeddings/
|   |   +- embedder.py         -- Step 4 : turn chunks into vectors
|   |- indexing/
|   |   +- faiss_index.py      -- Step 5 : build & save FAISS index
|   +- retrieval/
|       |- searcher.py         -- Step 6 : find the most relevant chunks
|       +- llm_responder.py    -- Step 7 : send chunks + question to LLM
|
+- scripts/
    |- build_index.py          <- run once per PDF to build the index
    +- query.py                <- run to ask questions
```

---

## Step-by-step setup

### Step 1 — Open the project in VS Code

1. Open **VS Code**
2. Go to **File -> Open Folder**
3. Select the `RAG` folder
4. VS Code will automatically use the `.venv` virtual environment

---

### Step 2 — Install dependencies

Open the **integrated terminal** in VS Code (`Ctrl + backtick`) and run:

```bash
pip install -r requirements.txt
```

> If packages are already installed you will see "Requirement already satisfied" — that is fine.

---

### Step 3 — Get a free Groq API key

Groq is the default LLM backend — it is **completely free**, requires no credit card, and is fast.

1. Go to [console.groq.com](https://console.groq.com) and sign up
2. Click **API Keys -> Create API Key**
3. Copy the key (starts with `gsk_`)

---

### Step 4 — Add your API key to `.env`

Open the `.env` file in VS Code and make sure it contains:

```
GROQ_API_KEY=gsk_your-key-here
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

> Only `GROQ_API_KEY` is needed to run the system. `ANTHROPIC_API_KEY` is optional (only used with `--backend claude`).  
> Never share this file or commit it to GitHub — it is already listed in `.gitignore`.

---

### Step 5 — Add your PDF

Copy your handbook PDF into the `data/raw/` folder:

```
data/
+- raw/
    +- ug-handbook.pdf   <- place your PDF here
```

---

### Step 6 — Build the index

Run this **once** per PDF (or whenever you change the PDF):

```bash
python scripts/build_index.py --pdf data/raw/ug-handbook.pdf
```

You will see output like this:

```
--- Step 1: Extracting text from PDF ---
--- Step 2: Cleaning text ---
Text length after cleaning: 19514 words
--- Step 3: Chunking text ---
[chunker] Saved 22 chunks -> data/processed/chunks.json
--- Step 4: Generating embeddings ---
[embedder] Generating embeddings for 22 chunks...
--- Step 5: Building FAISS index ---
[faiss_index] Built index with 22 vectors (dim=384)
Build complete. Run scripts/query.py to ask questions.
```

> The index is already built for `ug-handbook.pdf` — you can skip straight to Step 7.

---

### Step 7 — Ask questions

```bash
python scripts/query.py
```

Type any question and press Enter. The answer streams live in your terminal.

**Example questions to try:**
```
Your question: How are modules assessed?
Your question: What is the appeals process?
Your question: How do I contact my personal tutor?
Your question: What are the term dates?
```

Type `quit` to exit.

---

## Switching backends

```bash
python scripts/query.py                   # Groq (default — free, fast)
python scripts/query.py --backend claude  # Claude via Anthropic API (paid)
python scripts/query.py --backend ollama  # Local model via Ollama (offline)
python scripts/query.py --search-only     # Show retrieved chunks only, no LLM
```

---

## Switching to a different PDF

```bash
# 1. Copy your new PDF into data/raw/
# 2. Build a new index for it
python scripts/build_index.py --pdf data/raw/your-new-file.pdf

# 3. Ask questions as normal
python scripts/query.py
```

---

## Changing the model

Open `config.py` and edit the relevant line:

**Groq models (free):**
```python
GROQ_MODEL = "llama-3.1-8b-instant"      # fast, great for Q&A (default)
GROQ_MODEL = "llama-3.3-70b-versatile"   # smarter answers
GROQ_MODEL = "gemma2-9b-it"              # Google Gemma model
```

**Claude models (paid):**
```python
CLAUDE_MODEL = "claude-haiku-4-5"    # fast and cheap
CLAUDE_MODEL = "claude-sonnet-4-6"   # smarter, balanced
CLAUDE_MODEL = "claude-opus-4-7"     # most capable
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `GROQ_API_KEY not set` | Add your key to `.env` — must be named exactly `GROQ_API_KEY` |
| `model_decommissioned` error | Update `GROQ_MODEL` in `config.py` to a current model |
| `PDF not found` | Make sure the PDF is inside `data/raw/` and the filename matches |
| `No module named 'groq'` | Run `pip install -r requirements.txt` |
| `FileNotFoundError: chunks.json` | Run `build_index.py` before running `query.py` |
| Answers seem wrong | Run `query.py --search-only` to check which chunks were retrieved |
| SSL certificate error | Already fixed in code — no action needed |
