"""Find the three Kubernetes passages closest to a question, using local Ollama."""

import json
import math
import sys

import requests

# Use the same model and embedding code for documents and questions.
if __package__:
    from . import embeddings
else:
    import embeddings


def load_chunks():
    """Read the saved vectors once. Searching never changes the file."""
    path = embeddings.OUTPUT
    if not path.is_file():
        raise ValueError("No embeddings.json yet. Run python backend/embeddings.py first.")

    index = json.loads(path.read_text(encoding="utf-8"))
    if index["model"] != embeddings.MODEL or index["dimensions"] != embeddings.DIMENSIONS:
        raise ValueError("The model or vector size has changed. Run python backend/embeddings.py again.")
    if not index["chunks"]:
        raise ValueError("The index has no chunks. Check chunks.json and rebuild the embeddings.")
    return index["chunks"]


def cosine_similarity(a, b):
    """The cosine of the angle between two vectors. Higher means closer."""
    if len(a) != len(b):
        raise ValueError("The question and passage have different vector sizes.")

    dot_product = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    if not length_a or not length_b:
        raise ValueError("Cannot compare a zero vector.")

    score = dot_product / (length_a * length_b)
    if not math.isfinite(score):
        raise ValueError("Invalid vector values. Rebuild the embeddings.")
    return max(-1.0, min(1.0, score))  # Limit tiny rounding errors.


def search(question, chunks, top_k=3):
    """Return (score, chunk) pairs, highest score first."""
    if not question.strip():
        raise ValueError("Please enter a question.")

    # 1. Only the question needs a new vector.
    with requests.Session() as session:
        parts = embeddings.embed_parts(session, question.strip())
        question_vector = embeddings.combine(parts)

    # 2. Compare the question with every saved passage.
    results = []
    for chunk in chunks:
        score = cosine_similarity(question_vector, chunk["embedding"])
        results.append((score, chunk))

    # 3. Sort by score and keep the top matches.
    results.sort(key=lambda result: result[0], reverse=True)
    return results[:top_k]


def main():
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks. Model: {embeddings.MODEL}")
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Your question: ")
    matches = search(question, chunks)
    for rank, (score, chunk) in enumerate(matches, start=1):
        print(f"\n{rank}. {chunk['source']} | {chunk['section']}")
        print(f"Chunk: {chunk['id']} | Cosine similarity: {score:.4f}")
        print(chunk["text"])


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        raise SystemExit(f"Could not reach local Ollama. Open Ollama and retry. {error}")
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError) as error:
        raise SystemExit(f"Search stopped. {error}")
