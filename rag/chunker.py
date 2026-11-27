"""Step 2: split documents into overlapping chunks."""
from dataclasses import asdict, dataclass

import tiktoken

from .loader import Document

_enc = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    page: int
    start: int  # character offset within the page
    n_chars: int
    n_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)


def chunk_documents(docs: list[Document], chunk_size: int = 500, overlap: int = 100) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    step = chunk_size - overlap
    chunks: list[Chunk] = []
    for doc in docs:
        text = doc.text
        for start in range(0, len(text), step):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append(
                    Chunk(
                        id=len(chunks),
                        text=piece,
                        source=doc.source,
                        page=doc.page,
                        start=start,
                        n_chars=len(piece),
                        n_tokens=len(_enc.encode(piece)),
                    )
                )
            if start + chunk_size >= len(text):
                break
    return chunks
