"""Combine semantic and BM25 rankings using reciprocal rank fusion (RRF)."""

import sys

import requests

if __package__:
    from . import bm25_search, semantic_search
else:
    import bm25_search
    import semantic_search

RRF_K = 60  # Standard starting point for reciprocal rank fusion.


def fuse(semantic_hits, keyword_hits, top_k=3):
    """Give each chunk 1 / (60 + rank) points per list in which it appears."""
    scores = {}
    by_id = {}
    for hits in (semantic_hits, keyword_hits):
        for rank, (_, chunk) in enumerate(hits, 1):
            chunk_id = chunk["id"]
            by_id[chunk_id] = chunk
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_K + rank)

    # Break exact score ties by chunk ID for consistent results.
    ordered_ids = sorted(scores, key=lambda key: (-scores[key], key))
    return [(scores[key], by_id[key]) for key in ordered_ids[:top_k]]


def rank_lists(question, chunks, window=3):
    """Both methods search the same set of passages. Each returns up to window hits."""
    semantic = semantic_search.search(question, chunks, top_k=window)
    keyword = bm25_search.search(question, chunks, top_k=window)
    return semantic, keyword


def search(question, chunks, top_k=3, window=3):
    """Reusable entry point for the future answer generator."""
    if top_k < 1 or window < 1:
        raise ValueError("top_k and window must both be positive.")
    semantic, keyword = rank_lists(question, chunks, max(window, top_k))
    return fuse(semantic, keyword, top_k)


def main():
    # embeddings.json already contains text, IDs, sources and vectors.
    chunks = semantic_search.load_chunks()
    print(f"Searching {len(chunks)} chunks using semantic search and BM25.")
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Your question: ")
    semantic, keyword = rank_lists(question, chunks)
    results = fuse(semantic, keyword)

    # Show both original rankings so you can see why the final order changed.
    for name, hits in (("Semantic", semantic), ("BM25", keyword)):
        print(f"\n{name} top matches")
        if not hits:
            print("No matches")
        for rank, (_, chunk) in enumerate(hits, 1):
            print(f"{rank}. {chunk['id']} | {chunk['section']}")

    print("\nCombined results (reciprocal rank fusion)")
    for rank, (score, chunk) in enumerate(results, 1):
        print(f"\n{rank}. {chunk['source']} | {chunk['section']}")
        print(f"Chunk: {chunk['id']} | RRF score: {score:.6f}")
        print(chunk["text"])


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        raise SystemExit(f"Could not reach local Ollama. Open Ollama and retry. {error}")
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError) as error:
        raise SystemExit(f"Hybrid search stopped. {error}")
