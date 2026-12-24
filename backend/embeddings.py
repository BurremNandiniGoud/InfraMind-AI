"""Create a local vector for each Kubernetes chunk. Run python backend/embeddings.py."""

import json
import math
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
INPUT = DATA / "chunks.json"
OUTPUT = DATA / "embeddings.json"
URL = "http://127.0.0.1:11434/api/embed"
MODEL = "all-minilm"
DIMENSIONS = 384


def embed_parts(session, text):
    """Usually one request. Only split if Ollama rejects the input length."""
    payload = {"model": MODEL, "input": text, "truncate": False}
    response = session.post(URL, json=payload, timeout=120)

    if not response.ok:
        message = response.text.lower()
        too_long = any(phrase in message for phrase in (
            "exceeds the context", "exceeds context", "input too long",
            "input is too long", "input length exceeds", "context length exceeded",
        ))
        if too_long and len(text) > 1:
            # Split close to the middle, preferably between words.
            mid = len(text) // 2
            cut = min((i for i, c in enumerate(text) if c.isspace()),
                      key=lambda i: abs(i - mid), default=mid)
            if cut < len(text) // 4 or cut > 3 * len(text) // 4:
                cut = mid
            left = embed_parts(session, text[:cut].strip())
            right = embed_parts(session, text[cut:].strip())
            return left + right

        if response.status_code == 404:
            raise ValueError("Model unavailable. Check ollama list or run ollama pull all-minilm.")
        raise ValueError(f"Ollama returned {response.status_code}: {response.text[:300]}")

    result = response.json()
    vector = result["embeddings"][0]
    if len(vector) != DIMENSIONS or not all(math.isfinite(x) for x in vector):
        raise ValueError("Expected 384 finite numbers from all-minilm.")
    if not any(vector):
        raise ValueError("Ollama returned a zero vector.")
    return [vector]


def combine(parts):
    """Keep one vector per chunk, even for a long log or command."""
    if len(parts) == 1:
        return parts[0]

    # Average the vectors coordinate by coordinate, then restore unit length.
    average = [sum(column) / len(parts) for column in zip(*parts)]
    length = math.sqrt(sum(x * x for x in average))
    if not length:
        raise ValueError("Cannot normalize a zero vector.")
    return [x / length for x in average]


def main():
    # 1. Read the original passages without modifying chunks.json.
    chunks = json.loads(INPUT.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("No chunks found. Run python backend/chunking.py first.")

    # 2. Convert each passage into a vector using your local Ollama server.
    records = []
    seen_ids = set()
    split_count = 0
    print(f"Embedding {len(chunks)} chunks with {MODEL} ...")
    with requests.Session() as session:
        for number, chunk in enumerate(chunks, start=1):
            chunk_id = chunk["id"]
            text = chunk["text"].strip()
            if not text or chunk_id in seen_ids:
                raise ValueError(f"Empty text or duplicate ID in chunk {chunk_id}.")
            seen_ids.add(chunk_id)

            try:
                parts = embed_parts(session, text)
                vector = combine(parts)
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
                raise SystemExit(f"Stopped at {chunk_id}: {error}") from error

            # Copy the source, section, ID, text and other fields for later search.
            records.append({**chunk, "embedding": vector, "embedding_parts": len(parts)})
            if len(parts) > 1:
                split_count += 1
            if number % 25 == 0 or number == len(chunks):
                print(f"Processed {number}/{len(chunks)}", flush=True)

    # 3. Replace the output only after the complete run succeeds.
    index = {"model": MODEL, "dimensions": DIMENSIONS, "chunks": records}
    temp = OUTPUT.with_suffix(".json.tmp")
    temp.write_text(json.dumps(index, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(OUTPUT)

    print(f"Saved {len(records)} embeddings of {DIMENSIONS} dimensions each.")
    print(f"Chunks processed in smaller parts: {split_count}")
    print(f"File: {OUTPUT}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise SystemExit(f"Check data/processed/chunks.json and the output folder. {error}")
