"""Run from InfraMind-AI with: python backend/check_embedding.py"""

import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "processed" / "chunks.json"
URL = "http://127.0.0.1:11434/api/embed"


def main():
    # 1. Read one real Kubernetes passage from the chunking step.
    try:
        chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
        chunk = chunks[0]
        text = chunk["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty passage")
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        raise SystemExit("No usable chunks found. Run python backend/chunking.py first.")

    print("Total chunks:", len(chunks))
    print("Testing:", chunk.get("id"), "from", chunk.get("source"))
    print("Preview:", " ".join(text.split())[:120])
    print("Words:", len(text.split()))

    # 2. Ask local Ollama for one vector. Reject oversized input instead of cutting it.
    payload = {"model": "all-minilm", "input": text, "truncate": False}
    try:
        response = requests.post(URL, json=payload, timeout=120)
    except requests.RequestException as error:
        raise SystemExit(f"Open Ollama and try again. Connection error: {error}")

    if response.status_code == 404:
        raise SystemExit("Check the model with ollama list. If missing, run ollama pull all-minilm")
    if not response.ok:
        raise SystemExit(f"Ollama error {response.status_code}: {response.text}")

    # 3. Compare the variable input token count with the fixed output vector size.
    result = response.json()
    vector = result["embeddings"][0]
    print("Input tokens:", result.get("prompt_eval_count", "unavailable"))
    print("Embedding dimensions:", len(vector))
    print("First 5 values:", vector[:5])
    if len(vector) != 384:
        raise SystemExit("Unexpected vector size. Check which all-minilm model is installed.")


if __name__ == "__main__":
    main()
