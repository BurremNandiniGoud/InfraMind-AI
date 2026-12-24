"""Run a small regression check using the installed Ollama models and local index.

From the project root:
    python backend/evaluate_rag.py
    python backend/evaluate_rag.py --debug
    python backend/evaluate_rag.py --no-expand

Expected terms are test assertions only. They never go into search or prompts.
A passing keyword check still needs a human review for factual correctness.
"""

import argparse

import requests

if __package__:
    from . import rag
else:
    import rag

PULL = "Why can't Kubernetes pull the container image for my pod?"
POD = "Why is my Pod failing?"

# Each tuple contains acceptable ways to express one expected idea.
# An empty set of ideas means that the assistant should abstain.
CASES = [
    ("Initial image pull", PULL, "",
     [("ImagePullBackOff",), ("image name", "private registry")]),
    ("Registry authentication", PULL,
     "Failed to pull image: unauthorized: authentication required.",
     [("authentication", "authenticate"), ("imagePullSecrets",)]),
    ("Memory limit", POD, "OOMKilled",
     [("OOMKilled",), ("memory",)]),
    ("Repeated restarts", POD, "CrashLoopBackOff",
     [("CrashLoopBackOff",), ("repeated", "restart", "back-off")]),
    ("Unknown error", POD, "UnknownProblemXYZ999", []),
]


def check(text, expected):
    """Check for concepts in the body only, never in filenames or the question."""
    if not expected:
        return [] if not text.strip() else ["expected no unsupported answer"]
    normalized = " ".join(text.casefold().split())
    return [" or ".join(options) for options in expected
            if not any(term.casefold() in normalized for term in options)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-expand", action="store_true", help="Compare without query expansion.")
    parser.add_argument("--debug", action="store_true", help="Show evidence, searches and selection details.")
    args = parser.parse_args()
    chunks = rag.semantic_search.load_chunks()
    print(f"Loaded {len(chunks)} chunks. Query expansion enabled = {not args.no_expand}")
    passed = fallbacks = fallback_passes = 0
    histories = {}
    for number, (name, question, detail, expected) in enumerate(CASES, 1):
        print(f"\n{number}. {name}", flush=True)
        passages = rag.retrieve(question, detail, chunks=chunks,
                                previous=histories.get(question, ()), expand=not args.no_expand,
                                show_queries=args.debug)
        if not detail:
            histories[question] = passages
        rows = rag.rank_evidence(question, passages, detail)
        if args.debug:
            print(rag.build_context(passages, rows) if rows else "No evidence selected.")
        answer = rag.generate(question, passages, detail, rows)
        points = answer["points"]
        method = answer.get("method", "Unknown")
        fallback = method == "Document fallback"
        fallbacks += int(fallback)
        labels = " ".join(f"[{p['evidence_id']}]" for p in points)
        print(f"Evidence lines: {len(rows)} | {method} | Final citations: {labels or 'none'}")
        if answer.get("note"):
            print(answer["note"])

        evidence = " ".join(text for _, text in rows.values())
        output = " ".join(p["text"] for p in points)
        issues = []
        for stage, text in [("Evidence", evidence), ("Answer", output)]:
            missing = check(text, expected)
            if missing:
                issues.append(stage + " needs review (" + ", ".join(missing) + ")")

        for p in points:
            item = rows.get(p["evidence_id"])
            if item is None or item[0] != p["source"] or not (1 <= p["source"] <= len(passages)):
                issues.append("Invalid citation number")
            elif detail and item[1] != p["text"]:
                issues.append("Follow-up differs from its cited evidence")
            if rag.looks_clipped(p["text"]):
                issues.append(f"Possibly incomplete answer at [{p['evidence_id']}]")

        if points:
            for p in points:
                print(f"- {p['text']} [{p['evidence_id']}]")
        else:
            print("No answer returned." if expected else "No answer, as expected.")
        if issues:
            print("REVIEW - " + " | ".join(issues))
        else:
            print("PASS (document fallback)" if fallback else "PASS")
            passed += 1
            fallback_passes += int(fallback)
    print(f"\n{passed}/{len(CASES)} checks passed.")
    print(f"{passed - fallback_passes} passed without document fallback, including any correct abstentions.")
    print(f"Document fallback used in {fallbacks} cases, {fallback_passes} passed.")
    print("Checked terms, citation links and possible cutoffs. Read the answers for accuracy.")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except requests.ConnectionError:
        raise SystemExit("Open Ollama and check that both local models are available.")
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise SystemExit(f"Evaluation stopped. {error}")
