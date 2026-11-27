"""Step 3: turn text into embedding vectors with the OpenAI API."""
import os

import numpy as np
from dotenv import load_dotenv

DEFAULT_MODEL = "text-embedding-3-small"
_client = None


def _get_client():
    global _client
    if _client is None:
        load_dotenv()
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. Put it in a .env file in the project root.")
        from openai import OpenAI

        _client = OpenAI()
    return _client


def embed_texts(texts: list[str], model: str = DEFAULT_MODEL, batch_size: int = 100) -> np.ndarray:
    """Return an (n, dim) float32 array of L2-normalized embeddings."""
    client = _get_client()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        resp = client.embeddings.create(model=model, input=texts[i:i + batch_size])
        vectors.extend(d.embedding for d in resp.data)
    arr = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)
