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

# LLM (Ollama local)
OLLAMA_MODEL = "llama3"

# OpenAI (optional — for GPT-based answers)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = "gpt-3.5-turbo"
