"""Step 7 — Generate a grounded answer from retrieved chunks using an LLM."""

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


# ---------- Ollama (local LLaMA) ----------

def ask_ollama(question: str, context_chunks: list[str], model: str = "llama3") -> str:
    prompt = build_prompt(question, context_chunks)
    result = subprocess.run(
        ["ollama", "run", model, prompt],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Ollama error: {result.stderr}")
    return result.stdout.strip()


# ---------- OpenAI (cloud GPT) ----------

def ask_openai(question: str, context_chunks: list[str], model: str = "gpt-3.5-turbo") -> str:
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("Run: pip install openai")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set in .env")

    client = OpenAI(api_key=api_key)
    context = "\n\n".join(context_chunks)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"},
        ],
    )
    return response.choices[0].message.content.strip()
