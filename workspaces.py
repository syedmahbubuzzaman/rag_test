"""One private document index per user, stored in index_store/<user_id>/."""
import os
import threading
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from rag import RAGRetriever
from rag.embedder import embed_texts

INDEX_DIR = Path(os.getenv("INDEX_DIR") or Path(__file__).parent / "index_store")
INDEX_FILES = ("index.faiss", "vectors.npy", "chunks.json")  # written by VectorIndex.save

embed_fn = embed_texts  # tests may replace this


class Workspace:
    """A user's retriever and 2D projection. Hold `lock` while using either."""

    def __init__(self, directory: Path):
        self.retriever = RAGRetriever(store_dir=directory, embed_fn=embed_fn, verbose=True)
        self.pca: PCA | None = None
        self.lock = threading.Lock()

    def fit_pca(self) -> list[list[float]]:
        """Fit a 2D PCA on all stored vectors; return coords per chunk."""
        vecs = self.retriever.index.vectors
        if vecs is None or len(vecs) < 2:
            self.pca = None
            return [[0.0, 0.0] for _ in range(0 if vecs is None else len(vecs))]
        self.pca = PCA(n_components=2).fit(vecs)
        return self.pca.transform(vecs).tolist()

    def variance(self) -> list[float] | None:
        """Share of the variation shown by each of the two axes."""
        if self.pca is None:
            return None
        return np.nan_to_num(self.pca.explained_variance_ratio_).tolist()  # NaN if all vectors match


_workspaces: dict[str, Workspace] = {}
_guard = threading.Lock()


def get(user_id: str) -> Workspace:
    with _guard:
        if user_id not in _workspaces:
            _workspaces[user_id] = Workspace(INDEX_DIR / user_id)
        return _workspaces[user_id]


def remove(user_id: str) -> None:
    """Delete a user's saved index and forget it in memory."""
    workspace = get(user_id)
    with workspace.lock:
        directory = workspace.retriever.store_dir
        for name in INDEX_FILES:
            (directory / name).unlink(missing_ok=True)
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
        workspace.retriever.index.reset()
        workspace.pca = None
