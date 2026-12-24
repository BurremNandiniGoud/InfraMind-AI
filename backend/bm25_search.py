"""Search the text of InfraMind's Kubernetes chunks with BM25. Standard Python only."""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

CHUNKS = Path(__file__).resolve().parents[1] / "data" / "processed" / "chunks.json"
K1 = 1.2    # Controls how much repeated occurrences of a word help.
B = 0.75    # Controls the adjustment for chunk length.
STOP_WORDS = set(
    "a an is are the to this of in at on and or can how did should why what "
    "for my i you with we do does when if that it".split()
)


def tokenize(text):
    """Keep error names like ImagePullBackOff together. Ignore capitalization."""
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))
    return [word for word in words if word not in STOP_WORDS]


def load_chunks():
    if not CHUNKS.is_file():
        raise ValueError("Run python backend/chunking.py first.")
    return json.loads(CHUNKS.read_text(encoding="utf-8"))


def search(question, chunks, top_k=3):
    """Return up to top_k (score, chunk) pairs using only the passage text."""
    if not chunks:
        raise ValueError("No chunks found. Check data/processed/chunks.json.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    # 1. Count each query term once, even if it appears twice in the question.
    query = list(dict.fromkeys(tokenize(question)))
    if not query:
        return []

    # 2. Count terms within each chunk, then count chunks containing each term.
    counts = [Counter(tokenize(chunk["text"])) for chunk in chunks]
    document_frequency = Counter()
    for count in counts:
        document_frequency.update(count.keys())

    n = len(chunks)
    lengths = [sum(count.values()) for count in counts]
    average_length = sum(lengths) / n
    if average_length == 0:
        return []

    # 3. A term found in fewer chunks gets a larger inverse document frequency.
    idf = {}
    for term in query:
        df = document_frequency[term]
        idf[term] = math.log1p((n - df + 0.5) / (df + 0.5))

    # 4. Add the BM25 contribution of each matching term and rank the results.
    results = []
    for chunk, count, length in zip(chunks, counts, lengths):
        adjustment = K1 * (1 - B + B * length / average_length)
        score = 0.0
        for term in query:
            frequency = count[term]
            score += idf[term] * frequency * (K1 + 1) / (frequency + adjustment)
        if score > 0:
            results.append((score, chunk))

    results.sort(key=lambda result: result[0], reverse=True)
    return results[:top_k]


def main():
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks for BM25 keyword search.")
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Your question: ")
    results = search(question, chunks)
    print("Search terms:", ", ".join(dict.fromkeys(tokenize(question))) or "(none)")
    if not results:
        print("No matching keywords. Try a specific error name or different wording.")
    for rank, (score, chunk) in enumerate(results, 1):
        print(f"\n{rank}. {chunk['source']} | {chunk['section']}")
        print(f"Chunk: {chunk['id']} | BM25 score: {score:.4f}")
        print(chunk["text"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, EOFError) as error:
        raise SystemExit(f"BM25 search stopped. {error}")
