import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Project root
ROOT_DIR = Path(__file__).parent

# Directories
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Processed file paths
CLEANED_TEXT_PATH = DATA_PROCESSED_DIR / "handbook_clean.txt"
CHUNKS_PATH = DATA_PROCESSED_DIR / "chunks.json"
EMBEDDINGS_PATH = DATA_PROCESSED_DIR / "embeddings.npy"
FAISS_INDEX_PATH = DATA_PROCESSED_DIR / "faiss.index"

# Chunking settings
CHUNK_SIZE = 1000   # words per chunk
CHUNK_OVERLAP = 100 # words overlap between chunks

# Embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Retrieval
TOP_K = 3

# LLM — Ollama (local, no API key needed)
OLLAMA_MODEL = "llama3"          # or mistral, phi3, gemma2 etc.

# LLM — Groq (free cloud API, very fast)
# Get a free key at: https://console.groq.com
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.1-8b-instant"   # fast & free; upgrade options:
                                       #   "llama-3.3-70b-versatile"  -- smarter, still free
                                       #   "gemma2-9b-it"             -- Google's Gemma model

# LLM — Claude via Anthropic API
# Get a free-tier key at: https://console.anthropic.com
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CLAUDE_MODEL = "claude-haiku-4-5"   # fast & cheap for Q&A; upgrade options:
                                     #   "claude-sonnet-4-6"  — smarter, balanced
                                     #   "claude-opus-4-7"    — most capable
