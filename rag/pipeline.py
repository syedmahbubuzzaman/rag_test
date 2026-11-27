"""Glue: load -> chunk -> embed -> index -> query."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .chunker import Chunk, chunk_documents
from .embedder import embed_texts
from .index import VectorIndex
from .loader import load_file


@dataclass
class Hit:
    score: float
    chunk: Chunk


class RAGRetriever:
    def __init__(
        self,
        store_dir: str | Path | None = None,
        embed_fn: Callable[[list[str]], np.ndarray] = embed_texts,
        verbose: bool = False,
    ):
        self.store_dir = Path(store_dir) if store_dir else None
        self.embed_fn = embed_fn
        self.verbose = verbose
        self.index = VectorIndex.load(self.store_dir) if self.store_dir else VectorIndex()

    def _log(self, *args):
        if self.verbose:
            print(*args)

    def ingest(self, paths: list[str | Path], chunk_size: int = 500, overlap: int = 100, reset: bool = True):
        """Run the full ingestion pipeline. Returns (chunks, vectors) for inspection."""
        if reset:
            self.index.reset()
        docs = [d for p in paths for d in load_file(p)]
        self._log(f"[1/4 load]   {len(docs)} page(s)/doc(s), {sum(len(d.text) for d in docs)} chars")
        chunks = chunk_documents(docs, chunk_size, overlap)
        self._log(f"[2/4 chunk]  {len(chunks)} chunks (size={chunk_size}, overlap={overlap})")
        for c in chunks[:3]:
            self._log(f"             #{c.id} {c.source} p{c.page} @{c.start} ({c.n_tokens} tok): {c.text[:80]!r}")
        if not chunks:
            raise ValueError("No text could be extracted from the file(s).")
        vectors = self.embed_fn([c.text for c in chunks])
        self._log(f"[3/4 embed]  matrix shape {vectors.shape}; first vector[:6] = {np.round(vectors[0][:6], 4)}")
        self.index.add(chunks, vectors)
        self._log(f"[4/4 index]  {len(self.index.chunks)} vectors in index")
        if self.store_dir:
            self.index.save(self.store_dir)
        return chunks, vectors

    def query(self, text: str, k: int = 5) -> list[Hit]:
        qv = self.embed_fn([text])[0]
        self._log(f"[query] embedded query, dim={qv.shape[0]}")
        hits = [Hit(s, c) for s, c in self.index.search(qv, k)]
        for rank, h in enumerate(hits, 1):
            self._log(f"  {rank}. score={h.score:.4f} {h.chunk.source} p{h.chunk.page} #{h.chunk.id}: {h.chunk.text[:70]!r}")
        return hits
