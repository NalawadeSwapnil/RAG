"""Step 7 — Generate a grounded answer from retrieved chunks using an LLM.

Three backends are available:
  - ollama  : runs a model locally (no internet, no API key required)
  - groq    : Groq cloud API — free tier, very fast (https://console.groq.com)
  - claude  : Anthropic's Claude API — get a key at https://console.anthropic.com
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


# ---------- Groq (free cloud API — fast, no GPU needed) ----------

def ask_groq(question: str, context_chunks: list[str], model: str = "llama3-8b-8192") -> str:
    """
    Uses Groq's free cloud API — no GPU, no local storage, near-instant responses.

    Setup (one-time):
      1. pip install groq
      2. Sign up at https://console.groq.com — create a free API key
      3. Add  GROQ_API_KEY=your-key  to your .env file

    Model options (set GROQ_MODEL in config.py):
      llama3-8b-8192      — fastest, great for Q&A  (default)
      llama3-70b-8192     — smarter, still free
      mixtral-8x7b-32768  — longer context window
    """
    try:
        from groq import Groq
    except ImportError:
        raise ImportError("Run:  pip install groq")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not set.\n"
            "  1. Sign up at https://console.groq.com\n"
            "  2. Create a free API key\n"
            "  3. Add  GROQ_API_KEY=your-key  to your .env file"
        )

    import httpx
    # verify=False bypasses the Windows SSL certificate issue
    http_client = httpx.Client(verify=False)
    client = Groq(api_key=api_key, http_client=http_client)
    context = "\n\n".join(context_chunks)

    # Stream tokens live to the terminal
    collected = []
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"},
        ],
        max_tokens=1024,
        stream=True,
    )
    for chunk in stream:
        token = chunk.choices[0].delta.content or ""
        print(token, end="", flush=True)
        collected.append(token)

    print()  # newline after streamed answer
    return "".join(collected)


# ---------- Claude via Anthropic API ----------

def ask_claude(question: str, context_chunks: list[str], model: str = "claude-haiku-4-5") -> str:
    """
    Uses Claude through the official Anthropic SDK with:
      - Streaming  : tokens appear live in the terminal as Claude types
      - Prompt caching : the system prompt is cached to reduce cost on repeated queries

    Setup (one-time):
      1. pip install anthropic
      2. Sign up at https://console.anthropic.com -- create an API key (free tier available)
      3. Add  ANTHROPIC_API_KEY=your-key  to your .env file

    Model options (set CLAUDE_MODEL in config.py):
      claude-haiku-4-5    — fastest & cheapest, great for Q&A  (default)
      claude-sonnet-4-6   — smarter, still fast
      claude-opus-4-7     — most capable, use for complex questions
    """
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError("Run:  pip install anthropic")

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY not set.\n"
            "  1. Sign up at https://console.anthropic.com\n"
            "  2. Create an API key\n"
            "  3. Add  ANTHROPIC_API_KEY=your-key  to your .env file"
        )

    client = Anthropic(api_key=api_key)
    context = "\n\n".join(context_chunks)

    # Stream the response so tokens appear live in the terminal.
    # The system prompt has cache_control so it is cached after the first
    # request — subsequent queries pay ~10% of the normal cost for that prefix.
    collected = []
    with client.messages.stream(
        model=model,
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},  # cache stable prefix
            }
        ],
        messages=[
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            }
        ],
    ) as stream:
        for token in stream.text_stream:
            print(token, end="", flush=True)
            collected.append(token)

    print()  # newline after the streamed answer
    return "".join(collected)
