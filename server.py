#!/usr/bin/env python
"""API for the React PDF chat.

Run the API alone:   uvicorn server:app --port 8000
Run the whole app:   python main.py --web   (after: npm run build --prefix frontend)

When frontend/dist exists, this server also serves the built React app, so the
UI and the API share one address. Without it, only the API is served.
"""

import json
import os
import sys
import threading
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openai import APIStatusError, OpenAI
from pydantic import BaseModel

from main import (
    CHROMA_DIR,
    LocalEmbeddings,
    generate_answer,
    read_pdf,
    split_text,
)

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "uploads"
PDF_PATH = UPLOAD_DIR / "document.pdf"
SESSION_PATH = UPLOAD_DIR / "session.json"
DIST_DIR = ROOT / "frontend" / "dist"
COLLECTION_NAME = "pdf_chat"
MAX_BYTES = 20 * 1024 * 1024

load_dotenv(ROOT / ".env")

app = FastAPI(title="PDF Query")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_lock = threading.Lock()
_embedding = None
_store = None
_client = None


class Question(BaseModel):
    question: str


def get_embedding():
    global _embedding
    if _embedding is None:
        _embedding = LocalEmbeddings()
    return _embedding


def get_store():
    global _store
    if _store is None:
        from langchain_chroma import Chroma

        _store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embedding(),
            persist_directory=CHROMA_DIR,
        )
    return _store


def get_client():
    global _client
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Missing GROQ_API_KEY. Add it to .env.",
        )
    if _client is None:
        _client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    return _client


def read_session():
    if not SESSION_PATH.is_file():
        return None
    try:
        data = json.loads(SESSION_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    filename = data.get("filename")
    if not filename:
        return None
    return {"filename": filename, "chunks": int(data.get("chunks") or 0)}


def clear_session_files():
    if PDF_PATH.exists():
        PDF_PATH.unlink()
    if SESSION_PATH.exists():
        SESSION_PATH.unlink()


@app.get("/api/session")
def session():
    with _lock:
        saved = read_session()
        if saved is None:
            return {"active": False}
        count = get_store()._collection.count()
        if count == 0:
            return {"active": False}
        return {"active": True, "filename": saved["filename"], "chunks": count}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Upload a PDF file.")

    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="That PDF is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="PDF must be 20 MB or smaller.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="That file is not a PDF.")

    with _lock:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        PDF_PATH.write_bytes(data)
        try:
            texts = split_text(read_pdf(str(PDF_PATH)))
        except ValueError as exc:
            clear_session_files()
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            clear_session_files()
            print(exc, file=sys.stderr)
            raise HTTPException(
                status_code=400, detail="Could not read text from that PDF."
            ) from exc
        if not texts:
            clear_session_files()
            raise HTTPException(
                status_code=400, detail="The PDF produced no text chunks."
            )

        store = get_store()
        try:
            store.reset_collection()
            store.add_texts(texts)
        except Exception as exc:
            clear_session_files()
            print(exc, file=sys.stderr)
            raise HTTPException(
                status_code=500, detail="Could not index that PDF."
            ) from exc

        SESSION_PATH.write_text(
            json.dumps({"filename": filename, "chunks": len(texts)})
        )
        return {"filename": filename, "chunks": len(texts)}


@app.post("/api/ask")
def ask(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Enter a question.")

    with _lock:
        if read_session() is None or get_store()._collection.count() == 0:
            raise HTTPException(
                status_code=400, detail="Upload a PDF before asking a question."
            )
        docs_with_scores = get_store().similarity_search_with_score(question, k=4)
        docs = [doc for doc, _score in docs_with_scores]
        try:
            answer = generate_answer(get_client(), question, docs)
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except APIStatusError as exc:
            message = getattr(exc, "message", None) or "Groq could not answer that question."
            raise HTTPException(status_code=502, detail=message) from exc

    sources = []
    for doc, score in docs_with_scores:
        excerpt = " ".join(doc.page_content.split())
        if len(excerpt) > 180:
            excerpt = excerpt[:177] + "..."
        sources.append({"excerpt": excerpt, "score": round(float(score), 4)})
    return {"answer": answer, "sources": sources}


@app.post("/api/exit")
def exit_conversation():
    with _lock:
        if _store is not None:
            _store.reset_collection()
        clear_session_files()
    return {"active": False}


# Serve the built React app. This must stay last so the /api routes above win.
if (DIST_DIR / "index.html").is_file():

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found.")
        dist = DIST_DIR.resolve()
        candidate = (dist / path).resolve()
        if path and candidate.is_file() and dist in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(dist / "index.html")
