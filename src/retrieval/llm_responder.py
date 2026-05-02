"""Step 7 — Generate a grounded answer from retrieved chunks using an LLM.

Two backends are available:
  - ollama  : runs a model locally (no internet, no API key required)
  - groq    : free cloud API — get a key at https://console.groq.com
"""

import subprocess
import os

SYSTEM_PROMPT = (
    "You are a helpful assistant for university students. "
    "Use ONLY the handbook context provided to answer the question. "
    'If the answer is not in the context, say "This information is not available in the handbook."'
)


def build_prompt(question: str, context_chunks: list[str]) -> str:
    context = "\n\n".join(context_chunks)
    return f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"


# ---------- Ollama (local — no API key, works offline) ----------

def ask_ollama(question: str, context_chunks: list[str], model: str = "llama3") -> str:
    """
    Requires Ollama installed: https://ollama.com
    Pull a model first:  ollama pull llama3
    Small/fast options:  ollama pull phi3   |  ollama pull gemma2:2b
    """
    prompt = build_prompt(question, context_chunks)
    result = subprocess.run(
        ["ollama", "run", model, prompt],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Ollama error: {result.stderr}")
    return result.stdout.strip()


# ---------- Groq (free cloud API — fast, no billing setup) ----------

def ask_groq(question: str, context_chunks: list[str], model: str = "llama3-8b-8192") -> str:
    """
    Requires a free Groq API key:
      1. Sign up at https://console.groq.com
      2. Create an API key (free, no credit card)
      3. Add  GROQ_API_KEY=your-key  to your .env file

    Recommended free models:
      llama3-8b-8192      — fast, lightweight
      llama3-70b-8192     — smarter, still free
      mixtral-8x7b-32768  — great for long contexts
      gemma2-9b-it        — Google's Gemma 2
    """
    try:
        from groq import Groq
    except ImportError:
        raise ImportError("Run:  pip install groq")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not set.\n"
            "Get a free key at https://console.groq.com, then add it to your .env file."
        )

    client = Groq(api_key=api_key)
    context = "\n\n".join(context_chunks)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"},
        ],
    )
    return response.choices[0].message.content.strip()
