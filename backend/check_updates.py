"""Offline document update exercise for InfraMind-AI.

python backend/check_updates.py --demo   # Temporary Markdown and BM25 results
python backend/check_updates.py          # Read-only comparison of real files

Only searchable content, section names and IDs are compared. Formatting changes
ignored by the chunker do not count. This does not verify vector values.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import bm25_search, chunking
else:
    import bm25_search
    import chunking

DATA = Path(__file__).resolve().parents[1] / "data"


def preview(folder):
    """Use the project's existing parser without running its file-writing main()."""
    rows = []
    for path in sorted(folder.glob("*.md")):
        markdown = path.read_text(encoding="utf-8-sig")
        sections = chunking.read_sections(markdown, path.stem)
        for number, (heading, body) in enumerate(sections, 1):
            for part, text in enumerate(chunking.split_section(body), 1):
                rows.append({
                    "id": f"{path.stem}-{number:03}-{part:03}",
                    "source": path.name, "section": heading, "text": text,
                })
    return rows


def group_by_file(rows):
    """Group each document's searchable chunks so we can compare two versions."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source"]].append((row["id"], row["section"], row["text"]))
    return {name: sorted(parts) for name, parts in grouped.items()}


def changes(before, after):
    old, new = group_by_file(before), group_by_file(after)
    return {
        "Added": sorted(new.keys() - old.keys()),
        "Edited": sorted(k for k in new.keys() & old.keys() if new[k] != old[k]),
        "Removed": sorted(old.keys() - new.keys()),
    }


def report(before, after):
    diff = changes(before, after)
    for label, files in diff.items():
        if files:
            print(f"  {label}: {', '.join(files)}")
    if not any(diff.values()):
        print("  No searchable changes.")
        return False
    return True


def demo():
    """Use only fictional files in a fresh temporary directory."""
    question = "Who approves an Atlas rollback?"
    print("Local demonstration using temporary documents and BM25")
    print("Question:", question)
    with TemporaryDirectory(prefix="inframind-demo-") as temp:
        folder = Path(temp)
        (folder / "notes.md").write_text("# Notes\n\nTeam meetings happen weekly.", encoding="utf-8")
        live = preview(folder)
        doc = folder / "atlas.md"
        for title, team in [("Add the runbook", "Amber"), ("Save identical content", "Amber"),
                            ("Change the approver", "Cedar"), ("Remove the runbook", None)]:
            print("\n" + title)
            if team is None:
                doc.unlink()  # Only the fictional file created inside this demo.
            else:
                body = f"# Atlas\n\nTeam {team} approves an Atlas rollback."
                doc.write_text(body, encoding="utf-8")

            candidate = preview(folder)
            if report(live, candidate):
                live = candidate  # Replace only this demo's in-memory search data.
            hits = bm25_search.search(question, live, top_k=1)
            print("  BM25:", hits[0][1]["text"] if hits else "No matching document.")
    print("\nDemo complete. Your project documents and saved index were untouched.")


def inspect_project():
    """Check raw documents against both processing stages without modifying them."""
    raw = DATA / "raw"
    if not raw.is_dir() or not any(raw.glob("*.md")):
        raise ValueError("No Markdown files found in data/raw. Check the project folder.")
    current = preview(raw)
    files = group_by_file(current)
    print(f"Read-only check: {len(files)} searchable documents, {len(current)} chunks.")
    empty = sorted(p.name for p in raw.glob("*.md") if p.name not in files)
    if empty:
        print("Files without searchable text:", ", ".join(empty))
    mismatches = []
    for filename in ("chunks.json", "embeddings.json"):
        path = DATA / "processed" / filename
        print(f"\nCurrent Markdown compared with {filename}")
        if not path.is_file():
            print("  Missing saved file.")
            mismatches.append(filename)
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        rows = saved["chunks"] if filename == "embeddings.json" else saved
        if not isinstance(rows, list):
            raise ValueError(f"Unexpected format in {filename}.")
        if report(rows, current):
            mismatches.append(filename)
    if not current:
        print("\nNo searchable text found. Review the documents before rebuilding.")
    elif mismatches:
        print("\nReview the changes before rebuilding. No files were modified.")
    else:
        print("\nIN SYNC - both saved files match the searchable content.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Run the isolated BM25 demonstration.")
    args = parser.parse_args()
    try:
        if args.demo:
            demo()
        else:
            inspect_project()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Check stopped. {error}")
