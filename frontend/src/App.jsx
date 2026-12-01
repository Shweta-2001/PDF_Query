import { useEffect, useRef, useState } from "react";
import "./App.css";

async function api(path, options) {
  const response = await fetch(path, options);
  let data = {};
  try {
    data = await response.json();
  } catch {
    data = {};
  }
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : "Something went wrong.");
  }
  return data;
}

export default function App() {
  const [session, setSession] = useState(null);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [confirmExit, setConfirmExit] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const threadRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    api("/api/session")
      .then((data) => {
        if (!cancelled && data.active) {
          setSession({ filename: data.filename, chunks: data.chunks });
        }
      })
      .catch(() => {
        if (!cancelled) {
          setError("The API is not running. Start it with uvicorn, then refresh.");
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (threadRef.current) {
      threadRef.current.scrollTop = threadRef.current.scrollHeight;
    }
  }, [messages, busy]);

  function uploadFile(file) {
    if (!file || busy) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Choose a PDF file.");
      return;
    }
    const body = new FormData();
    body.append("file", file);
    setBusy("upload");
    setError("");
    api("/api/upload", { method: "POST", body })
      .then((data) => {
        setSession({ filename: data.filename, chunks: data.chunks });
        setMessages([]);
        setNotice("");
        setQuestion("");
      })
      .catch((err) => setError(err.message))
      .finally(() => setBusy(""));
  }

  function onAsk(event) {
    event.preventDefault();
    const text = question.trim();
    if (!text || busy) return;
    setQuestion("");
    setError("");
    setMessages((current) => [...current, { role: "user", text }]);
    setBusy("ask");
    api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text }),
    })
      .then((data) => {
        setMessages((current) => [
          ...current,
          { role: "assistant", text: data.answer, sources: data.sources },
        ]);
      })
      .catch((err) => {
        setMessages((current) => [
          ...current,
          { role: "assistant", text: err.message, failed: true },
        ]);
      })
      .finally(() => setBusy(""));
  }

  function onExit() {
    setBusy("exit");
    setError("");
    api("/api/exit", { method: "POST" })
      .then(() => {
        setSession(null);
        setMessages([]);
        setQuestion("");
        setConfirmExit(false);
        setNotice("Conversation ended. Upload another PDF when you are ready.");
      })
      .catch((err) => setError(err.message))
      .finally(() => setBusy(""));
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Local document chat</p>
          <h1>PDF Query</h1>
        </div>
        {session && (
          <button
            type="button"
            className="exit"
            onClick={() => setConfirmExit(true)}
            disabled={busy === "exit" || confirmExit}
          >
            Exit conversation
          </button>
        )}
      </header>

      {error && (
        <p className="banner" role="alert">
          {error}
        </p>
      )}

      {!session && (
        <section className="upload-panel">
          {notice && <p className="notice">{notice}</p>}
          <label
            className={dragOver ? "drop drop-active" : "drop"}
            onDragOver={(event) => {
              event.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragOver(false);
              uploadFile(event.dataTransfer.files?.[0]);
            }}
          >
            <input
              type="file"
              accept="application/pdf,.pdf"
              aria-label="Upload a PDF"
              disabled={busy === "upload"}
              onChange={(event) => {
                uploadFile(event.target.files?.[0]);
                event.target.value = "";
              }}
            />
            <span className="drop-title">
              {busy === "upload" ? "Reading the PDF…" : "Upload a PDF"}
            </span>
            <span className="drop-copy">
              Drop a file here or click to choose one. Questions stay on this
              document until you exit.
            </span>
          </label>
        </section>
      )}

      {session && (
        <section className="chat">
          <div className="doc-line">
            <strong>{session.filename}</strong>
            <span>
              {session.chunks} text {session.chunks === 1 ? "chunk" : "chunks"}
            </span>
          </div>

          {confirmExit && (
            <div className="confirm" role="dialog" aria-label="Exit conversation">
              <p>End this conversation and remove the PDF?</p>
              <div>
                <button
                  type="button"
                  onClick={() => setConfirmExit(false)}
                  disabled={busy === "exit"}
                >
                  Stay
                </button>
                <button
                  type="button"
                  className="danger"
                  onClick={onExit}
                  disabled={busy === "exit"}
                >
                  {busy === "exit" ? "Ending…" : "Exit"}
                </button>
              </div>
            </div>
          )}

          <div className="thread" ref={threadRef} aria-live="polite">
            {messages.length === 0 && (
              <p className="empty">Ask a question about {session.filename}.</p>
            )}
            {messages.map((message, index) => (
              <article
                key={index}
                className={
                  message.role === "user" ? "bubble mine" : "bubble reply"
                }
              >
                <p className={message.failed ? "failed" : undefined}>{message.text}</p>
                {message.sources?.length > 0 && (
                  <details>
                    <summary>Passages used</summary>
                    <ul>
                      {message.sources.map((source, sourceIndex) => (
                        <li key={sourceIndex}>{source.excerpt}</li>
                      ))}
                    </ul>
                  </details>
                )}
              </article>
            ))}
            {busy === "ask" && <p className="pending">Looking through the document…</p>}
          </div>

          <form className="composer" onSubmit={onAsk}>
            <input
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="Ask a question"
              aria-label="Question"
              disabled={busy === "ask" || busy === "exit"}
            />
            <button type="submit" disabled={busy === "ask" || !question.trim()}>
              Ask
            </button>
          </form>
        </section>
      )}
    </main>
  );
}
