"""
llm_utils.py
=============
Implements the "Generation" half of RAG — taking a retrieved context chunk
and a user's question, and asking a real LLM to compose a grounded natural
language answer from it.

This is kept in its own module (separate from app.py) on purpose: it's a
clean example of "separation of concerns" — the retrieval logic doesn't
need to know or care which LLM provider is used, and the LLM-calling logic
doesn't need to know how retrieval works. You can point to this file
structure in the interview as a deliberate design choice.

Supports three provider modes, all through plain HTTP (the `requests`
library) rather than provider SDKs, so there's only one dependency and the
raw REST API contract is fully visible/explainable:

1. Anthropic Claude   -> https://api.anthropic.com/v1/messages
2. OpenAI GPT         -> https://api.openai.com/v1/chat/completions
3. Any OpenAI-compatible endpoint (free/local) -> same shape as OpenAI,
   different base_url. This covers:
      - Groq            (https://api.groq.com/openai/v1)      -> free tier
      - OpenRouter       (https://openrouter.ai/api/v1)         -> free models available
      - Ollama (local)   (http://localhost:11434/v1)            -> completely free, no API key,
                                                                    runs a small LLM on your own machine
"""

import requests

PROMPT_TEMPLATE = """You are an internal HR assistant. Answer the employee's
question using ONLY the context provided below. Be concise (2-4 sentences).
If the answer is not fully contained in the context, say so honestly instead
of guessing.

Context:
\"\"\"
{context}
\"\"\"

Question: {question}

Answer:"""


def call_anthropic(question: str, context: str, api_key: str,
                    model: str = "claude-sonnet-4-6") -> str:
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": 300,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["content"][0]["text"].strip()


def call_openai_compatible(question: str, context: str, api_key: str,
                            base_url: str, model: str) -> str:
    """
    Works for OpenAI itself, Groq, OpenRouter, and local Ollama —
    they all implement the same /chat/completions request/response shape.
    For local Ollama, api_key can be any non-empty placeholder string
    since Ollama doesn't check it.
    """
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 300,
            "temperature": 0.2,
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def generate_augmented_answer(question: str, context: str, provider: str,
                               api_key: str = "", model: str = "",
                               base_url: str = "") -> str:
    """
    Single entry point used by app.py. Dispatches to the right provider.
    Raises exceptions on failure — the caller (app.py) is responsible for
    catching them and falling back to the raw retrieved chunk.
    """
    if provider == "Anthropic Claude":
        return call_anthropic(question, context, api_key, model or "claude-sonnet-4-6")

    elif provider == "OpenAI GPT":
        return call_openai_compatible(
            question, context, api_key,
            base_url="https://api.openai.com/v1",
            model=model or "gpt-4o-mini",
        )

    elif provider == "Free / OpenAI-compatible (Groq, OpenRouter, Ollama)":
        return call_openai_compatible(
            question, context, api_key or "not-needed",
            base_url=base_url or "https://api.groq.com/openai/v1",
            model=model or "llama-3.1-8b-instant",
        )

    else:
        raise ValueError(f"Unknown provider: {provider}")
