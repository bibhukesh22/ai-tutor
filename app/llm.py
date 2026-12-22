
"""Functions for communicating with Ollama."""

import httpx
import numpy as np

from app.config import OLLAMA_URL, CHAT_MODEL, EMBED_MODEL


def get_embedding(text: str, is_query: bool = False):
    """Convert text into a numerical embedding."""

    prefix = "search_query: " if is_query else "search_document: "
    prompt = prefix + text

    response = httpx.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": prompt
        },
        timeout=120.0
    )

    response.raise_for_status()

    embedding = response.json()["embedding"]

    vector = np.array(embedding, dtype=np.float32)

    # Normalize the vector for cosine similarity.
    norm = np.linalg.norm(vector)

    if norm > 0:
        vector = vector / norm

    return vector.tolist()


def generate_answer(prompt: str):
    """Generate a response using the local chat model."""

    response = httpx.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": CHAT_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "num_predict": 200}
        },
        timeout=180.0
    )

    response.raise_for_status()

    return response.json()["response"]
