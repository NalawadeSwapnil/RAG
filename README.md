# RAG — Handbook Question Answering System

Ask questions about any university PDF handbook in plain English.  
Uses **SentenceTransformers + FAISS** for retrieval and **Claude (Anthropic)** for answers.

---

## How it works

```
Your PDF  →  Extract text  →  Clean  →  Chunk  →  Embed  →  FAISS Index
                                                                   ↓
Your question  →  Embed question  →  Search index  →  Top chunks  →  Claude  →  Answer
```

---

## Project structure

```
RAG/
├── .env                        ← your API key lives here (never shared)
├── .env.example                ← template showing what .env should look like
├── config.py                   ← all settings in one place
├── requirements.txt
│
├── data/
│   ├── raw/                    ← put your PDF files here
│   └── processed/              ← auto-generated (chunks, embeddings, index)
│
├── src/
│   ├── ingestion/
│   │   ├── pdf_extractor.py    ── Step 1 : PDF  -> plain text
│   │   └── text_cleaner.py     ── Step 2 : remove noise / normalise
│   ├── chunking/
│   │   └── chunker.py          ── Step 3 : split text into overlapping chunks
│   ├── embeddings/
│   │   └── embedder.py         ── Step 4 : turn chunks into vectors
│   ├── indexing/
│   │   └── faiss_index.py      ── Step 5 : build & save FAISS index
│   └── retrieval/
│       ├── searcher.py         ── Step 6 : find the most relevant chunks
│       └── llm_responder.py    ── Step 7 : send chunks + question to Claude
│
└── scripts/
    ├── build_index.py          ← run once per PDF to build the index
    └── query.py                ← run to ask questions
```

---

## Step-by-step setup

### Step 1 — Open the project in VS Code

1. Open **VS Code**
2. Go to **File → Open Folder**
3. Select the `RAG` folder
4. VS Code will automatically use the `.venv` virtual environment

---

### Step 2 — Install dependencies

Open the **integrated terminal** in VS Code (`Ctrl + `` ` ``) and run:

```bash
pip install -r requirements.txt
```

> If packages are already installed you will see "Requirement already satisfied" — that is fine.

---

### Step 3 — Add your Anthropic API key

1. In the VS Code Explorer, open the file called **`.env`**
2. It should look like this — make sure it says `ANTHROPIC_API_KEY`:

```
ANTHROPIC_API_KEY=sk-ant-...your key here...
```

> **Where to get a key:** go to [console.anthropic.com](https://console.anthropic.com) → sign up → API Keys → Create Key.  
> Never share this file or commit it to GitHub — it is already listed in `.gitignore`.

---

### Step 4 — Add your PDF

Copy your handbook PDF into the `data/raw/` folder.  
The `ug-handbook.pdf` is already there from a previous step.

```
data/
└── raw/
    └── ug-handbook.pdf   ← already here
```

To use a different PDF, just copy it into `data/raw/`.

---

### Step 5 — Build the index

Run this **once** per PDF (or whenever you change the PDF):

```bash
python scripts/build_index.py --pdf data/raw/ug-handbook.pdf
```

You will see output like this:

```
--- Step 1: Extracting text from PDF ---
[pdf_extractor] Saved extracted text -> data/processed/handbook_clean.txt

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

> ✅ The `ug-handbook.pdf` index is **already built** — you can skip to Step 6.

---

### Step 6 — Ask questions

```bash
python scripts/query.py
```

Type any question and press Enter. Claude will answer based on the handbook content.

**Example questions to try:**
```
Your question: How are modules assessed?
Your question: What is the appeals process?
Your question: How do I contact my personal tutor?
Your question: What are the term dates?
```

Type `quit` to exit.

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

## Changing the Claude model

Open `config.py` and change the `CLAUDE_MODEL` line:

```python
CLAUDE_MODEL = "claude-haiku-4-5"    # fast and cheap (default)
CLAUDE_MODEL = "claude-sonnet-4-6"   # smarter, still fast
CLAUDE_MODEL = "claude-opus-4-7"     # most capable
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ANTHROPIC_API_KEY not set` | Check your `.env` file — variable must be named exactly `ANTHROPIC_API_KEY` |
| `PDF not found` | Make sure the PDF is inside `data/raw/` and the filename matches |
| `No module named 'anthropic'` | Run `pip install -r requirements.txt` |
| `FileNotFoundError: chunks.json` | Run `build_index.py` first before running `query.py` |
| Answers seem wrong | Run `query.py --search-only` to see which chunks were retrieved |
