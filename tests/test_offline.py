"""Offline test using a fake hash-based embedder (no API key needed).
Run: .venv/bin/python tests/test_offline.py"""
import hashlib
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
# set before importing the app, so real accounts and documents are never touched
os.environ["AUTH_DB"] = str(tmp / "users.db")
os.environ["INDEX_DIR"] = str(tmp / "indexes")
os.environ["JWT_SECRET"] = "test-secret-" + "x" * 32
os.environ["COOKIE_SECURE"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from fastapi.testclient import TestClient

import app as appmod
import workspaces
from auth.db import connect
from auth.security import COOKIE_NAME, create_token
from rag import RAGRetriever


def fake_embed(texts, dim=64):
    out = np.zeros((len(texts), dim), dtype="float32")
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)


workspaces.embed_fn = fake_embed
sample = tmp / "sample.txt"
sample.write_text(
    ("Cats are small carnivorous mammals kept as pets. " * 20)
    + ("Python is a programming language used for web backends and data science. " * 20)
    + ("The Eiffel Tower is in Paris France and was built in 1889. " * 20)
)

# pipeline + save/load round trip
r = RAGRetriever(store_dir=tmp / "store", embed_fn=fake_embed, verbose=True)
chunks, vecs = r.ingest([sample], chunk_size=300, overlap=50)
assert len(chunks) > 3 and vecs.shape == (len(chunks), 64)
hits = r.query("programming language python", k=3)
assert "Python" in hits[0].chunk.text, hits[0].chunk.text
r2 = RAGRetriever(store_dir=tmp / "store", embed_fn=fake_embed)
assert len(r2.index.chunks) == len(chunks)
assert "Eiffel" in r2.query("Eiffel Tower Paris", k=1)[0].chunk.text


def new_client(username=None, password="password123"):
    client = TestClient(appmod.app)
    if username:
        body = {"username": username, "full_name": username.title(), "email": f"{username}@example.com", "password": password}
        assert client.post("/auth/users", json=body).status_code == 201
        assert client.post("/auth/login", json={"username": username, "password": password}).status_code == 200
    return client


def ingest(client):
    with sample.open("rb") as f:
        return client.post("/ingest", files={"files": ("sample.txt", f)}, data={"chunk_size": 300, "overlap": 50})


# logged out
anon = new_client()
assert anon.get("/health").json() == {"status": "ok"}
assert anon.get("/").status_code == 200
assert anon.get("/architecture.svg").headers["content-type"].startswith("image/svg+xml")
for method, url in [("get", "/chunks"), ("post", "/ingest"), ("post", "/query"), ("post", "/answer"),
                    ("delete", "/documents"), ("get", "/auth/me"), ("get", "/auth/users")]:
    assert getattr(anon, method)(url).status_code == 401, url

# accounts
alice, bob = new_client("alice"), new_client("bob")
me = alice.get("/auth/me").json()
assert me["role"] == "user" and "password_hash" not in me
cookie = alice.post("/auth/login", json={"username": "alice", "password": "password123"}).headers["set-cookie"].lower()
assert "httponly" in cookie and "samesite=strict" in cookie
assert anon.post("/auth/login", json={"username": "alice", "password": "wrong-password"}).status_code == 401
assert anon.post("/auth/login", json={"username": "nobody", "password": "password123"}).status_code == 401
assert anon.post("/auth/login", json={"username": "alice", "password": "password123", "role": "admin"}).status_code == 403
dup = {"username": "alice", "full_name": "A", "password": "password123"}
assert anon.post("/auth/users", json=dup).status_code == 409
assert anon.post("/auth/users", json={**dup, "username": "carol", "password": "short"}).status_code == 422
sneaky = anon.post("/auth/users", json={**dup, "username": "mallory", "role": "admin"}).json()
assert sneaky["role"] == "user"

# documents are private
assert alice.post("/query", json={"query": "x"}).status_code == 400
j = ingest(alice).json()
assert j["n_chunks"] == len(chunks), j
assert len(j["variance"]) == 2 and 0 < sum(j["variance"]) <= 1.000001
ch = j["chunks"][0]
assert {"id", "source", "page", "start", "n_tokens", "embedding", "xy"} <= ch.keys()
assert ch["embedding"]["dim"] == 64 and len(ch["embedding"]["preview"]) == 16
q = alice.post("/query", json={"query": "Eiffel Tower", "k": 2}).json()
assert len(q["hits"]) == 2 and len(q["query_xy"]) == 2 and "Eiffel" in q["hits"][0]["chunk"]["text"]
assert bob.get("/chunks").json() == {"n_chunks": 0, "chunks": [], "variance": None}
assert bob.post("/query", json={"query": "Eiffel"}).status_code == 400
assert bob.post("/answer", json={"query": "Eiffel", "chunk_ids": [0]}).status_code == 400
with sample.open("rb") as f:
    assert "Unsupported" in alice.post("/ingest", files={"files": ("x.docx", b"hi")}).json()["detail"]

# remove documents, including after a restart
alice_dir = tmp / "indexes" / me["id"]
assert ingest(alice).status_code == 200 and ingest(bob).status_code == 200
bob_dir = tmp / "indexes" / bob.get("/auth/me").json()["id"]
assert alice_dir.exists() and bob_dir.exists()
assert alice.delete("/documents").status_code == 204
assert not alice_dir.exists() and bob_dir.exists()
workspaces._workspaces.clear()  # as after a restart
assert alice.get("/chunks").json()["chunks"] == []
assert len(bob.get("/chunks").json()["chunks"]) == len(chunks)

# an expired session keeps the documents
assert ingest(alice).status_code == 200
expired = TestClient(appmod.app)
expired.cookies.set(COOKIE_NAME, create_token(me["id"], timedelta(seconds=-1)))
assert expired.get("/chunks").status_code == 401
assert expired.post("/auth/logout").json() == {"documents_removed": False}
assert alice_dir.exists()

# logout removes only that user's documents
assert alice.post("/auth/logout").json() == {"documents_removed": True}
assert alice.get("/auth/me").status_code == 401
assert not alice_dir.exists() and bob_dir.exists()

# admin
bob_id = bob.get("/auth/me").json()["id"]
assert bob.delete(f"/auth/users/{me['id']}").status_code == 403
assert bob.get("/auth/users").status_code == 403  # only admins see the user list
root = new_client("root")
with connect() as db:
    db.execute("UPDATE users SET role = 'admin' WHERE username = 'root'")
root_id = root.get("/auth/me").json()["id"]
assert root.delete(f"/auth/users/{root_id}").status_code == 403
assert {u["username"] for u in root.get("/auth/users").json()} == {"alice", "bob", "mallory", "root"}
assert root.delete(f"/auth/users/{bob_id}").status_code == 204
assert root.delete(f"/auth/users/{bob_id}").status_code == 404
assert bob.get("/chunks").status_code == 401 and not bob_dir.exists()
print("ALL OK")
