"""Step 4: store vectors in a FAISS index and search them."""
import json
from pathlib import Path

import faiss
import numpy as np

from .chunker import Chunk


class VectorIndex:
    """Cosine-similarity search (inner product on normalized vectors)."""

    def __init__(self):
        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None  # kept so the UI can show/plot them

    def reset(self):
        self.index, self.chunks, self.vectors = None, [], None

    def add(self, chunks: list[Chunk], vectors: np.ndarray):
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[float, Chunk]]:
        if self.index is None or not self.chunks:
            return []
        scores, ids = self.index.search(query_vec.reshape(1, -1).astype("float32"), min(k, len(self.chunks)))
        return [(float(s), self.chunks[i]) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def save(self, directory: str | Path):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            return
        faiss.write_index(self.index, str(d / "index.faiss"))
        np.save(d / "vectors.npy", self.vectors)
        (d / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks]))

    @classmethod
    def load(cls, directory: str | Path) -> "VectorIndex":
        d = Path(directory)
        obj = cls()
        if (d / "index.faiss").exists():
            obj.index = faiss.read_index(str(d / "index.faiss"))
            obj.vectors = np.load(d / "vectors.npy")
            obj.chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())]
        return obj
