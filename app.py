"""FastAPI backend + static frontend. Run: uvicorn app:app --reload"""
import shutil
import tempfile
import time
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import workspaces
from auth import routes as auth_routes
from auth.db import init_db
from auth.security import CurrentUser
from rag.generator import generate_answer

init_db()
app = FastAPI(title="Simple RAG retrieval")
app.include_router(auth_routes.router)
STATIC = Path(__file__).parent / "static"
DIAGRAM = Path(__file__).parent / "docs" / "architecture.svg"  # also used by the README


def current_workspace(user: CurrentUser) -> workspaces.Workspace:
    """The logged-in user's own documents; 401 if logged out."""
    return workspaces.get(user["id"])


Mine = Annotated[workspaces.Workspace, Depends(current_workspace)]


def _documents(ws: workspaces.Workspace) -> dict:
    coords = ws.fit_pca()
    vecs = ws.retriever.index.vectors
    chunks = []
    for i, c in enumerate(ws.retriever.index.chunks):
        v = vecs[i]
        chunks.append(
            {
                **c.to_dict(),
                "embedding": {
                    "dim": int(v.shape[0]),
                    "norm": float(np.linalg.norm(v)),
                    "preview": [round(float(x), 5) for x in v[:16]],
                    "min": float(v.min()),
                    "max": float(v.max()),
                },
                "xy": coords[i],
            }
        )
    return {"n_chunks": len(chunks), "chunks": chunks, "variance": ws.variance()}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(
    ws: Mine,
    files: list[UploadFile] = File(...),
    chunk_size: int = Form(500),
    overlap: int = Form(100),
):
    tmp = Path(tempfile.mkdtemp())
    try:
        paths = []
        for f in files:
            p = tmp / Path(f.filename or "upload").name
            with p.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            paths.append(p)
        with ws.lock:
            try:
                ws.retriever.ingest(paths, chunk_size=chunk_size, overlap=overlap)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except RuntimeError as e:  # e.g. missing API key
                raise HTTPException(status_code=500, detail=str(e))
            return _documents(ws)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.get("/chunks")
def chunks(ws: Mine):
    with ws.lock:
        return _documents(ws)


@app.delete("/documents", status_code=204)
def remove_documents(user: CurrentUser):
    workspaces.remove(user["id"])


class QueryIn(BaseModel):
    query: str
    k: int = 5


@app.post("/query")
def query(body: QueryIn, ws: Mine):
    with ws.lock:
        if not ws.retriever.index.chunks:
            raise HTTPException(status_code=400, detail="No documents ingested yet.")
        qv = ws.retriever.embed_fn([body.query])[0]
        hits = ws.retriever.index.search(qv, body.k)
        if ws.pca is None:
            ws.fit_pca()
        qxy = ws.pca.transform(qv.reshape(1, -1))[0].tolist() if ws.pca is not None else [0.0, 0.0]
    return {
        "query_xy": qxy,
        "hits": [{"score": s, "chunk": c.to_dict()} for s, c in hits],
    }


class AnswerIn(BaseModel):
    query: str
    chunk_ids: list[int]  # the hits returned by /query, best first


@app.post("/answer")
def answer(body: AnswerIn, ws: Mine):
    with ws.lock:
        by_id = {c.id: c for c in ws.retriever.index.chunks}
    chunks = [by_id[i] for i in body.chunk_ids if i in by_id]
    if not chunks:
        raise HTTPException(status_code=400, detail="No matching chunks to answer from.")
    start = time.perf_counter()
    try:
        text = generate_answer(body.query, chunks)  # outside the lock: this can take a while
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"answer": text, "seconds": round(time.perf_counter() - start, 2)}


@app.get("/")
def index_page():
    return FileResponse(STATIC / "index.html")


@app.get("/architecture.svg")
def architecture():
    return FileResponse(DIAGRAM, media_type="image/svg+xml")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
