"""Run from the project root with python -m uvicorn backend.api:app --reload."""

from collections import Counter
from contextlib import contextmanager
from threading import Lock

import requests
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import rag, semantic_search, update_index
from .document_reader import MAX_BYTES, DocumentError, read_document

app = FastAPI(
    title="InfraMind AI",
    description="Upload a small, trusted file. Then ask a question with a source citation.",
    version="0.2.0",
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

# The original indexer writes two files. Use one server worker and stop --watch.
index_lock = Lock()


@app.middleware("http")
async def local_requests(request: Request, call_next):
    """Reject form submissions from other websites in this local demo."""
    origin = request.headers.get("origin")
    if request.method == "POST" and origin and origin != str(request.base_url).rstrip("/"):
        return JSONResponse({"detail": "Open the API on this computer."}, status_code=403)
    return await call_next(request)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@contextmanager
def handle_local_errors():
    """Translate errors from the existing command-line modules into HTTP responses."""
    try:
        yield
    except requests.Timeout as exc:
        raise HTTPException(504, "Ollama timed out. Try a shorter document.") from exc
    except requests.RequestException as exc:
        raise HTTPException(503, "Check that Ollama is running with both models installed.") from exc
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise HTTPException(422, "Check the document, local index and Ollama models.") from exc
    except OSError as exc:
        raise HTTPException(500, "Could not read or write the local index.") from exc


def load_index():
    if not semantic_search.embeddings.OUTPUT.is_file():
        return []
    return semantic_search.load_chunks()


@app.get("/documents")
def documents():
    """List the documents that are searchable right now."""
    with handle_local_errors(), index_lock:
        chunks = load_index()
    counts = Counter(chunk["source"] for chunk in chunks)
    return {"total_chunks": len(chunks), "documents": dict(sorted(counts.items()))}


@app.post("/documents", status_code=201)
def upload(file: UploadFile):
    """Extract text, save a Markdown copy and update the index before returning."""
    try:
        content = file.file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, "Maximum file size is 5 MiB.")
        name, text = read_document(file.filename or "", content)
    except DocumentError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        file.file.close()

    data = update_index.DATA
    target = data / "raw" / name
    with handle_local_errors(), index_lock:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Exclusive creation protects an existing file from being overwritten.
            output = target.open("x", encoding="utf-8", newline="\n")
        except FileExistsError as exc:
            raise HTTPException(409, f"{name} already exists. Use a different filename.") from exc

        try:
            with output:
                output.write(text)
            update_index.refresh(data, apply=True)
        except Exception:
            # Roll back just the new copy on a failed upload or embedding request.
            target.unlink(missing_ok=True)
            raise

        chunks = load_index()
        return {
            "source": name,
            "new_document_chunks": sum(c["source"] == name for c in chunks),
            "total_chunks": len(chunks),
        }


class Question(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        json_schema_extra={"examples": [{
            "question": "Who approves Orion leave requests?",
            "source": "upload-orion-txt.md",
        }]},
    )
    question: str = Field(min_length=1, max_length=1200)
    source: str | None = Field(default=None, min_length=1, max_length=200)
    detail: str = Field(default="", max_length=1200)
    expand: bool = True


@app.post("/ask")
def ask(query: Question):
    """Search one source by its returned name, or omit source to search everything."""
    with handle_local_errors():
        # Load a consistent snapshot, then release the lock before model inference.
        with index_lock:
            chunks = load_index()
        if not chunks:
            raise HTTPException(409, "Upload a document before asking a question.")
        if query.source:
            chunks = [c for c in chunks if c["source"] == query.source]
            if not chunks:
                raise HTTPException(404, "Unknown source. See GET /documents for exact names.")

        passages = rag.retrieve(query.question, query.detail, chunks=chunks, expand=query.expand)
        lines = rag.rank_evidence(query.question, passages, query.detail)
        result = rag.generate(query.question, passages, query.detail, lines)
        answers = []
        for point in result["points"]:
            number = point["evidence_id"]
            source, evidence = lines[number]
            chunk = passages[source - 1]
            answers.append({
                "text": point["text"],
                "citation": rag.source_label(chunk, evidence),
                "evidence": evidence,
            })
        return {
            "answered": bool(answers),
            "answers": answers,
            "method": result["method"],
            "follow_up": result.get("follow_up", ""),
        }
