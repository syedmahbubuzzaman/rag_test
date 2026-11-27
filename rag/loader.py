"""Step 1: load a file and extract its text."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    text: str
    source: str  # file name
    page: int  # 1-based page number (1 for non-PDF files)


def load_file(path: str | Path) -> list[Document]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [
            Document(text=(page.extract_text() or ""), source=path.name, page=i)
            for i, page in enumerate(reader.pages, start=1)
        ]
    if suffix in {".txt", ".md"}:
        return [Document(text=path.read_text(encoding="utf-8", errors="ignore"), source=path.name, page=1)]
    raise ValueError(f"Unsupported file type: {suffix} (use .pdf, .txt or .md)")
