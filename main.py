#!/usr/bin/env python
"""Query a PDF with a local Chroma database and Groq's free chat model."""

import argparse
import os
import sys
import time

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from dotenv import load_dotenv
from langchain.text_splitter import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from openai import OpenAI, RateLimitError
from PyPDF2 import PdfReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "qa_nomic_demo"

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CHAT_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def require_env(name, hint):
    value = os.getenv(name, "").strip()
    if not value:
        print(f"Missing {name}. {hint}", file=sys.stderr)
        sys.exit(1)
    return value


def read_pdf(path):
    reader = PdfReader(path)
    raw_text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            raw_text += content
    if not raw_text.strip():
        raise ValueError(f"No text extracted from {path}.")
    return raw_text


def split_text(raw_text):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=800,
        chunk_overlap=200,
        length_function=len,
    )
    return splitter.split_text(raw_text)


def call_with_retry(action):
    for attempt in range(5):
        try:
            return action()
        except RateLimitError:
            wait = 2 ** attempt
            print(f"Groq rate limit reached. Waiting {wait}s...", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("Groq rate limit is still active. Try again in a minute.")


class LocalEmbeddings(Embeddings):
    """Local MiniLM embeddings. Groq no longer serves an embedding model."""

    def __init__(self):
        self._model = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts):
        vectors = self._model(list(texts))
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def message_text(message):
    content = message.content
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("text"):
                parts.append(part["text"])
        if parts:
            return "\n".join(parts).strip()
    reasoning = getattr(message, "reasoning", None)
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    return "The model returned an empty answer."


def generate_answer(client, question, docs):
    context = "\n\n".join(doc.page_content for doc in docs)
    response = call_with_retry(
        lambda: client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0.2,
            max_tokens=512,
            extra_body={"reasoning_effort": "low"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the question using only the context. "
                        "If the context does not contain the answer, say you do not know."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
    )
    return message_text(response.choices[0].message)


EXIT_COMMANDS = {"quit", "exit", "q"}


def is_exit_command(text):
    return text.strip().lower().rstrip(".!") in EXIT_COMMANDS


def ask_questions(vector_store, client):
    first_question = True
    while True:
        prompt = (
            "\nEnter your question (or type 'quit' or 'exit'): "
            if first_question
            else "\nWhat's your next question (or type 'quit' or 'exit'): "
        )
        try:
            query_text = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if is_exit_command(query_text):
            print("Goodbye.")
            break
        if not query_text:
            continue

        first_question = False
        docs_with_scores = vector_store.similarity_search_with_score(query_text, k=4)
        docs = [doc for doc, _score in docs_with_scores]
        print('\nQUESTION: "%s"' % query_text)
        try:
            answer = generate_answer(client, query_text, docs)
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            sys.exit(1)
        print('ANSWER: "%s"\n' % answer)

        print("FIRST DOCUMENTS BY RELEVANCE:")
        for doc, score in docs_with_scores:
            print('    [%0.4f] "%s ..."' % (score, doc.page_content[:84]))


def run_web(host, port):
    """Serve the React app and the API together from one address."""
    index = os.path.join(BASE_DIR, "frontend", "dist", "index.html")
    if not os.path.isfile(index):
        print(
            "The React app is not built yet. Run these once, then try again:\n"
            "  npm install --prefix frontend\n"
            "  npm run build --prefix frontend",
            file=sys.stderr,
        )
        sys.exit(1)

    import uvicorn

    from server import app

    print("Open http://%s:%d/ in your browser. Press Ctrl+C to stop." % (host, port))
    uvicorn.run(app, host=host, port=port)


def main():
    parser = argparse.ArgumentParser(
        description="Query a PDF with a local Chroma database and Groq's free chat API."
    )
    parser.add_argument(
        "pdf",
        nargs="?",
        default="/Users/shwebais/Downloads/Spring-Boot-Fundamentals.pdf",
        help="Path to the PDF file (default: Spring-Boot-Fundamentals.pdf in Downloads)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Run the web app (React UI + API) instead of the terminal chat",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address for --web (default: 127.0.0.1; use 0.0.0.0 to deploy)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT") or 8000),
        help="Port for --web (default: $PORT or 8000)",
    )
    args = parser.parse_args()

    if args.web:
        run_web(args.host, args.port)
        return

    load_dotenv()
    groq_api_key = require_env(
        "GROQ_API_KEY",
        "Create a free key at https://console.groq.com/keys and add it to .env.",
    )

    if not os.path.isfile(args.pdf):
        print(f"PDF not found: {args.pdf}", file=sys.stderr)
        sys.exit(1)

    try:
        raw_text = read_pdf(args.pdf)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
    texts = split_text(raw_text)
    if not texts:
        print("The PDF produced no text chunks.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=groq_api_key, base_url=GROQ_BASE_URL)
    embedding = LocalEmbeddings()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=CHROMA_DIR,
    )
    existing = vector_store._collection.count()
    if existing:
        print("Using %i existing chunks in %s." % (existing, CHROMA_DIR))
        print("Delete that folder to re-index the PDF.")
    else:
        print(
            "Indexing with local %s. Answering with %s (Groq)."
            % (EMBEDDING_MODEL, CHAT_MODEL)
        )
        vector_store.add_texts(texts)
        print("Inserted %i text chunks." % len(texts))
    ask_questions(vector_store, client)


if __name__ == "__main__":
    main()
