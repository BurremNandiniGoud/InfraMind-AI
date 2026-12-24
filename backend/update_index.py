"""Refresh InfraMind's local index. Run from the InfraMind-AI folder.

python backend/update_index.py           Preview only
python backend/update_index.py --demo    Test on a temporary copy
python backend/update_index.py --apply   Update the project's two JSON files
python backend/update_index.py --watch   Apply updates every 10 seconds until Ctrl+C

Run one updater at a time. Do not run the full indexing scripts concurrently.
"""

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

if __package__:
    from . import check_updates, embeddings
else:
    import check_updates
    import embeddings

DATA = Path(__file__).resolve().parents[1] / "data"
FILES = ("chunks.json", "embeddings.json")


def load(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def read_cache(index):
    """Only reuse vectors for the same model, dimensions and exact input text."""
    cache = {}
    if (index.get("model"), index.get("dimensions")) != (embeddings.MODEL, embeddings.DIMENSIONS):
        return cache
    for row in index["chunks"]:
        vector = row.get("embedding")
        if (isinstance(vector, list) and len(vector) == embeddings.DIMENSIONS
                and all(type(x) in (float, int) and math.isfinite(x) for x in vector)
                and any(vector)):
            cache[row["text"].strip()] = (vector, row.get("embedding_parts", 1))
    return cache


def save_pair(folder, chunks, index):
    """Stage both files, then replace each. Roll back the first on a write error."""
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder, prefix="index-stage-") as work:
        stage = Path(work)
        for filename, data in zip(FILES, (chunks, index)):
            (stage / filename).write_text(
                json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        first, second = [folder / name for name in FILES]
        old = stage / "old-chunks.json"
        if first.exists():
            shutil.copyfile(first, old)
        (stage / first.name).replace(first)
        try:
            (stage / second.name).replace(second)
        except (OSError, KeyboardInterrupt):
            if old.exists():
                old.replace(first)
            else:
                first.unlink()
            raise


def refresh(data, *, apply=False):
    """Preview all Markdown using the existing chunker. Embed only cache misses."""
    raw, folder = data / "raw", data / "processed"
    rows = check_updates.preview(raw)
    if not rows:
        raise ValueError("No searchable Markdown in data/raw. Keeping the saved index.")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate chunk ID. Check your Markdown filenames.")
    empty = {p.name for p in raw.glob("*.md")} - {r["source"] for r in rows}
    if empty:
        raise ValueError("Empty document detected. Check " + ", ".join(sorted(empty)))

    old_rows = load(folder / FILES[0], [])
    old_index = load(folder / FILES[1], {"chunks": []})
    previous = old_index["chunks"]
    cache = read_cache(old_index)
    missing = list(dict.fromkeys(r["text"].strip() for r in rows if r["text"].strip() not in cache))
    reused = sum(r["text"].strip() in cache for r in rows)
    check_updates.report(previous, rows)
    print(f"  Chunks: {len(rows)} | Reusable vectors: {reused} | New texts: {len(missing)}")

    def fields(records):
        return [(r["id"], r["source"], r["section"], r["text"]) for r in records]

    if not missing and fields(previous) == fields(rows) == fields(old_rows):
        if all(r.get("embedding") == cache[r["text"].strip()][0] for r in previous):
            print("  IN SYNC. No files changed.")
            return
    if not apply:
        print("  Preview only. Review the changes before using --apply.")
        return

    # The existing functions handle long text and validate MiniLM's 384 values.
    with requests.Session() as session:
        for number, text in enumerate(missing, 1):
            parts = embeddings.embed_parts(session, text)
            cache[text] = (embeddings.combine(parts), len(parts))
            if number % 25 == 0 or number == len(missing):
                print(f"  Embedded {number}/{len(missing)} new texts.", flush=True)

    # Reconstruct from today's documents so removed chunks cannot linger.
    records = []
    for row in rows:
        vector, count = cache[row["text"].strip()]
        records.append({**row, "embedding": vector, "embedding_parts": count})
    if check_updates.preview(raw) != rows:
        raise ValueError("Documents changed during indexing. Retry to use the latest files.")
    index = {"model": embeddings.MODEL, "dimensions": embeddings.DIMENSIONS, "chunks": records}
    save_pair(folder, rows, index)
    print("  Saved both index files.")


def demo():
    """Exercise the real updater in isolation. Never write to the project's data."""
    print("Temporary index test. The project data will stay unchanged.")
    with TemporaryDirectory(prefix="inframind-test-") as temp:
        copy = Path(temp)
        raw = copy / "raw"
        raw.mkdir()
        # Use the existing index if it matches the project. Never re-embed the
        # full project for a demo, even if the saved index is missing or stale.
        existing = load(DATA / "processed" / FILES[1], {"chunks": []})
        current = check_updates.preview(DATA / "raw")
        cached = read_cache(existing)
        if current and all(r["text"].strip() in cached for r in current):
            for path in (DATA / "raw").glob("*.md"):
                shutil.copyfile(path, raw / path.name)
            (copy / "processed").mkdir()
            for name in FILES:
                src = DATA / "processed" / name
                if src.exists():
                    shutil.copyfile(src, copy / "processed" / name)
        else:
            print("Using a small sample because the saved index needs an update.")
            (raw / "notes.md").write_text("# Notes\n\nMeetings take place weekly.", encoding="utf-8")

        doc = raw / "atlas-update-test.md"
        if doc.exists():
            raise ValueError("Demo filename already used. No project documents were changed.")
        for action, team in (("Add", "Amber"), ("Unchanged", "Amber"),
                             ("Edit", "Cedar"), ("Remove", None)):
            print("\n" + action)
            if team:
                doc.write_text(f"# Atlas\n\nTeam {team} approves an Atlas rollback.", encoding="utf-8")
            else:
                doc.unlink()  # Only this test file in the temporary directory.
            refresh(copy, apply=True)
            index = load(copy / "processed" / FILES[1], {})
            saved = [r for r in index["chunks"] if r["source"] == doc.name]
            expected = [f"Team {team} approves an Atlas rollback."] if team else []
            if [row["text"] for row in saved] != expected:
                raise ValueError("Demo failed. The saved text did not match the test document.")
    print("\nDEMO PASSED. Your project index was not changed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Test changes on temporary copies.")
    mode.add_argument("--apply", action="store_true", help="Save changes to the local index once.")
    mode.add_argument("--watch", action="store_true", help="Save on changes every 10 seconds.")
    args = parser.parse_args()
    if args.demo:
        demo()
    elif args.watch:
        print("Watching data/raw. Changes, including removals, update the index. Ctrl+C stops.")
        previous = None
        while True:
            snapshot = check_updates.preview(DATA / "raw")
            if snapshot != previous:
                refresh(DATA, apply=True)
                previous = snapshot
            time.sleep(10)
    else:
        refresh(DATA, apply=args.apply)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
    except requests.ConnectionError:
        raise SystemExit("Open Ollama and make sure all-minilm is installed, then retry.")
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
            requests.RequestException) as error:
        raise SystemExit(f"Update stopped. {error}")
