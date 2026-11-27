# RAG Application

A small, readable RAG (Retrieval-Augmented Generation) app. Log in, upload PDF, TXT or Markdown files, and ask questions about them. The app finds the passages that best match your question, and a local [Ollama](https://ollama.com) model writes an answer that cites them.

> **Privacy:** answers are generated on your machine, but search uses OpenAI embeddings. The text of your documents and your questions are sent to OpenAI.

![RAG pipeline: sign in, ingestion, query and answer](docs/architecture.png)

## Features

- **Accounts:** self-registration, an **Admin login** switch, and admin-only user management
- **Private documents:** each account has its own index
- **Answers with citations:** only the cited passages are listed under each answer, with the response time
- **Passage map:** a 2D view of your passages on a grid, coloured by file, with the matches numbered
- **Inspection panels:** match scores, passage text, metadata and embedding vectors
- **Update notices:** a closed panel shows **New** when its content changes
- **Settings:** passages per question, passage size and overlap

## Getting started

You need Python 3.10 or newer, an OpenAI API key and [Ollama](https://ollama.com).

```bash
# 1. Install
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
# edit .env: set OPENAI_API_KEY, and set JWT_SECRET to the value printed above

# 3. Get the local model
ollama pull qwen3.5:4b

# 4. Run, then open http://127.0.0.1:8000
uvicorn app:app --reload
```

Create an account on the web page. To make it an admin:

```bash
.venv/bin/python -m auth.set_role USERNAME admin
```

Then log in with the **Admin login** switch on.

### Configuration

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` | yes | | Embeddings |
| `JWT_SECRET` | yes | | Signs login tokens, at least 32 characters |
| `OLLAMA_MODEL` | no | `qwen3.5:4b` | Answer model |
| `OLLAMA_URL` | no | `http://localhost:11434` | Ollama server |
| `COOKIE_SECURE` | no | `false` | Set to `true` when served over HTTPS |

### Command line and tests

```bash
python demo.py path/to/file.pdf "your question"   # no login, saves nothing
.venv/bin/python tests/test_offline.py            # no API key or Ollama needed
```

## Supported files

| Type | Notes |
|---|---|
| PDF (`.pdf`) | Text must be selectable. Scanned or photographed pages are not read, and password-protected files fail |
| Plain text (`.txt`) | UTF-8 works best. Unreadable characters are skipped |
| Markdown (`.md`) | Read as plain text |

## Architecture

```mermaid
flowchart LR
    subgraph Client["Client"]
        UI["Browser UI<br/>static/index.html"]
        CLI["CLI<br/>demo.py"]
    end

    subgraph Server["FastAPI server"]
        direction TB
        AUTH["auth/<br/>login, logout, users"]
        APP["app.py<br/>/ingest /chunks /query<br/>/answer /documents"]
        WS["workspaces.py<br/>one index and PCA per user"]
    end

    subgraph Core["rag/ package"]
        direction TB
        R["pipeline.py<br/>RAGRetriever"]
        L["loader.py"]
        C["chunker.py"]
        EM["embedder.py"]
        VI["index.py<br/>VectorIndex"]
        GEN["generator.py"]
    end

    USERS[("data/users.db<br/>SQLite")]
    DISK[("index_store/&lt;user_id&gt;/")]
    OAI["OpenAI API<br/>text-embedding-3-small"]
    OLL["Ollama, local<br/>qwen3.5:4b"]

    UI -->|HTTP with session cookie| AUTH
    UI -->|HTTP with session cookie| APP
    AUTH --> USERS
    AUTH -->|remove documents| WS
    APP -->|who is calling| AUTH
    APP --> WS
    APP --> GEN
    WS --> R
    CLI --> R
    CLI --> GEN
    R --> L
    R --> C
    R --> EM
    R --> VI
    EM <--> OAI
    VI <-->|save and load| DISK
    GEN <--> OLL
```

## Sign in and access control

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Browser UI
    participant API as auth/routes.py
    participant DB as users.db
    participant WS as workspaces.py

    User->>UI: Username, password, Admin login switch
    UI->>API: POST /auth/login
    API->>DB: Look up the username
    DB-->>API: Password hash and role
    alt Wrong username or password
        API-->>UI: 401
    else Role does not match the switch
        API-->>UI: 403
    else Accepted
        API-->>UI: Account, plus JWT in an HttpOnly cookie for 1 hour
    end

    User->>UI: Log out
    UI->>API: POST /auth/logout
    API->>WS: Delete this user's documents
    API-->>UI: Cookie cleared
```

- Passwords are hashed with bcrypt. The cookie is HttpOnly and SameSite=strict.
- New accounts are always regular users. The switch only chooses the kind of login and grants nothing.
- Only admins can see the user list (names and emails) and delete accounts.

### When documents are deleted

| Event | Your documents |
|---|---|
| **Remove documents** button | Deleted |
| **Log out** | Deleted, including for the same account open elsewhere |
| An admin deletes the account | Deleted |
| Session expires, tab closed, page reloaded | Kept |

## Ingestion pipeline

What happens when you upload files (`POST /ingest`):

```mermaid
flowchart TD
    A["Upload files<br/>chunk_size=500, overlap=100"] --> AU{"Logged in?"}
    AU -- No --> X1["401"]
    AU -- Yes --> B

    B["<b>1. Load</b> (loader.py)<br/>PDF: one Document per page<br/>TXT and MD: one Document per file<br/>Other types: error 400"]
    B --> C["<b>2. Chunk</b> (chunker.py)<br/>Sliding window over each page's characters<br/>step = chunk_size - overlap<br/>Keeps source, page, offset and token count"]
    C --> D{"Any text?"}
    D -- No --> X2["400: No text could be extracted"]
    D -- Yes --> E["<b>3. Embed</b> (embedder.py)<br/>Batches of 100 passages to OpenAI<br/>L2-normalized float32 vectors"]
    E --> F["<b>4. Index</b> (index.py)<br/>FAISS IndexFlatIP<br/>inner product on unit vectors = cosine similarity"]
    F --> G["Save to index_store/&lt;user_id&gt;/<br/>index.faiss, vectors.npy, chunks.json"]
    G --> H["Fit 2D PCA<br/>Return passages and map coordinates"]
```

## Question and answer pipeline

The page makes two requests, so matches appear on the map before the answer is written.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Browser UI
    participant API as app.py
    participant OAI as OpenAI API
    participant IDX as Your FAISS index
    participant GEN as generator.py
    participant OLL as Ollama (local)

    User->>UI: Ask a question
    UI->>API: POST /query with query and k
    alt No documents
        API-->>UI: 400
    else Documents indexed
        API->>OAI: Embed the question
        OAI-->>API: Query vector
        API->>IDX: Top k by cosine similarity
        IDX-->>API: Scores and passages
        API-->>UI: query_xy and hits
        UI-->>User: Update passage map and match scores
    end

    UI->>API: POST /answer with query and chunk_ids
    API->>GEN: Question and those passages
    GEN->>OLL: Numbered passages and answering rules
    OLL-->>GEN: Answer with citations
    GEN-->>API: Answer text
    API-->>UI: answer and seconds
    UI-->>User: Answer and only the cited sources
```

The model is told to answer only from the numbered passages, cite them like `[1]`, say when it does not know, and ignore instructions found inside documents. It can still be wrong, so check the sources.

## Data model

```mermaid
classDiagram
    class User {
        +str id
        +str username
        +str full_name
        +str email
        +str password_hash
        +str role
    }
    class Workspace {
        +RAGRetriever retriever
        +PCA pca
        +Lock lock
        +fit_pca()
        +variance()
    }
    class RAGRetriever {
        +VectorIndex index
        +embed_fn
        +ingest(paths, chunk_size, overlap, reset)
        +query(text, k)
    }
    class VectorIndex {
        +faiss.Index index
        +list~Chunk~ chunks
        +ndarray vectors
        +add(chunks, vectors)
        +search(query_vec, k)
        +save(directory)
        +load(directory)
        +reset()
    }
    class Document {
        +str text
        +str source
        +int page
    }
    class Chunk {
        +int id
        +str text
        +str source
        +int page
        +int start
        +int n_chars
        +int n_tokens
    }
    class Hit {
        +float score
        +Chunk chunk
    }

    User "1" --> "1" Workspace : owns
    Workspace "1" *-- "1" RAGRetriever
    RAGRetriever "1" *-- "1" VectorIndex
    VectorIndex "1" o-- "*" Chunk
    Document --> Chunk : chunk_documents()
    RAGRetriever ..> Hit : returns
    Hit --> Chunk
```

## API

Routes marked "login" return 401 without a valid session. Routes marked "admin" also return 403 to regular users.

| Method | Path | Access | Description |
|--------|------|--------|-------------|
| `GET`  | `/` | open | The web page |
| `GET`  | `/architecture.svg` | open | The detailed diagram, linked from the login page |
| `GET`  | `/health` | open | `{status}` |
| `POST` | `/auth/users` | open | Register `{username, full_name, email, password}`. Password: 8 characters to 72 bytes |
| `POST` | `/auth/login` | open | `{username, password, role}`. Sets the session cookie |
| `POST` | `/auth/logout` | open | Deletes your documents and clears the cookie. Returns `{documents_removed}` |
| `GET`  | `/auth/me` | login | The current account |
| `GET`  | `/auth/users` | admin | List accounts |
| `DELETE` | `/auth/users/{id}` | admin | Delete another account and its documents |
| `POST` | `/ingest` | login | Multipart: `files[]`, `chunk_size`, `overlap`. Replaces your index. Returns `{n_chunks, chunks, variance}` |
| `GET`  | `/chunks` | login | Same shape as `/ingest`: passages with embedding stats and 2D coordinates |
| `DELETE` | `/documents` | login | Delete your documents |
| `POST` | `/query` | login | `{query, k=5}`. Returns `{query_xy, hits}` |
| `POST` | `/answer` | login | `{query, chunk_ids}`. Returns `{answer, seconds}` |

## Project structure

```
.
├── app.py              # FastAPI app: document, search and answer routes
├── workspaces.py       # One index and PCA projection per user
├── auth/
│   ├── db.py           # SQLite users table
│   ├── security.py     # bcrypt, JWT cookie, current user, admin check
│   ├── routes.py       # Login, logout, register, list and delete users
│   ├── schemas.py      # Request bodies
│   └── set_role.py     # Make an account an admin
├── rag/
│   ├── loader.py       # Step 1: file → Documents
│   ├── chunker.py      # Step 2: Documents → overlapping chunks
│   ├── embedder.py     # Step 3: chunks → normalized OpenAI embeddings
│   ├── index.py        # Step 4: FAISS store, search, save and load
│   ├── generator.py    # Step 5: answer from retrieved chunks (Ollama)
│   └── pipeline.py     # RAGRetriever: ties steps 1 to 4 together
├── static/index.html   # Web page
├── docs/               # Architecture diagram (PNG and SVG)
├── demo.py             # Command-line walkthrough
├── tests/test_offline.py
├── requirements.txt
└── .env.example
```

## Limitations

- Anyone who can reach the server can register and use your OpenAI key, so run it only on a trusted network.
- Each upload replaces your documents. A file that fails to load can leave you with none loaded until you upload again.
- Each question is answered on its own, with no conversation memory.
- Accounts (`data/`), indexes (`index_store/`) and `.env` are git-ignored. Keep them out of version control.

## Future improvements

Planned, not yet implemented.

- Login rate limiting
- Password change or reset
- HTTPS setup
- More file types:

| Type | Why | Effort |
|---|---|---|
| Word (`.docx`) | Most common missing format | Small, adds `python-docx` |
| Web page (`.html`) | Saved articles | Small, strip tags |
| Spreadsheet (`.csv`) | Tabular data | Small, but searches over tables are weaker |
| Scanned PDF or image | Photos and scans | Larger, needs OCR |
