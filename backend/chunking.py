"""Split the downloaded Kubernetes guides into searchable passages.

Run from the InfraMind-AI folder with: python backend/chunking.py
This step uses only the Python standard library. No model or network is needed.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed" / "chunks.json"

# These limits count whitespace-separated words, not model tokens.
CHUNK_SIZE = 100
OVERLAP = 15


def split_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """Use a sliding window within one section. Preserve internal line breaks."""
    if not 0 <= overlap < size:
        raise ValueError("Use 0 <= overlap < size")

    # Capture each word together with the whitespace that follows it.
    words = re.findall(r"\S+\s*", text)
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + size, len(words))
        chunk = "".join(words[start:end]).rstrip()
        chunks.append(chunk)

        if end == len(words):
            break
        start = end - overlap

    return chunks


def clean_shortcode(match):
    """Keep useful text from common Kubernetes website formatting tags."""
    tag = match.group(1).strip()
    if tag.startswith("heading "):
        return "Next steps" if "whatsnext" in tag else "Prerequisites"
    if tag.startswith("glossary_tooltip"):
        label = re.search(r'text="([^"]+)"', tag) or re.search(r'term_id="([^"]+)"', tag)
        return label.group(1) if label else ""
    if tag.startswith("code_sample"):
        path = re.search(r'file="([^"]+)"', tag)
        return "Example file: " + path.group(1) if path else ""
    if tag.startswith("tab "):
        name = re.search(r'name="([^"]+)"', tag)
        return name.group(1) if name else ""
    return ""


def read_sections(markdown, fallback_title):
    """Read the title and group lines under their Markdown heading paths."""
    title = fallback_title
    # Only the first --- block is page metadata. Later --- lines can be YAML.
    header = re.match(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", markdown, re.S)
    if header:
        name = re.search(r"^title:[ \t]*(.+)$", header.group(1), re.M)
        if name:
            title = name.group(1).strip().strip("\"'")
        markdown = markdown[header.end():]

    markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.S)
    markdown = re.sub(r"\{\{[<%](.*?)[>%]\}\}", clean_shortcode, markdown, flags=re.S)

    headings = {}
    lines = []
    fence = ""
    sections = []

    def save_section():
        body = "\n".join(lines).strip()
        if body:
            section = " > ".join([title] + list(headings.values()))
            sections.append((section, body))
        lines.clear()

    for line in markdown.splitlines():
        # A line such as "# restart the app" inside a code block is not a heading.
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            if not fence:
                fence = marker.group(1)
            elif line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = ""

        heading = re.match(r"^ {0,3}(#{1,6})\s+(.+)$", line) if not fence else None
        if heading:
            save_section()
            level = len(heading.group(1))
            # Moving back to a parent heading ends all its previous subsections.
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = re.sub(r"\s*\{#[^}]+\}\s*$", "", heading.group(2)).strip()
        else:
            lines.append(line)

    save_section()
    return sections


def split_code(block, size):
    """Split oversized fenced examples at line breaks and repeat the fences."""
    first, *lines, last = block.rstrip().splitlines()
    budget = size - len(first.split()) - len(last.split())
    if budget < 1:
        raise ValueError("Chunk size is too small for this code fence")

    current = []
    used = 0
    for line in lines:
        # Only a single line longer than the entire budget needs a word split.
        parts = [line] if len(line.split()) <= budget else split_text(line, budget, 0)
        for part in parts:
            count = len(part.split())
            if current and used + count > budget:
                yield "\n".join([first, *current, last])
                current = []
                used = 0
            current.append(part)
            used += count
    if used:
        yield "\n".join([first, *current, last])


def split_section(body):
    """Apply normal overlap to prose and keep code examples readable."""
    if len(body.split()) <= CHUNK_SIZE:
        return [body]

    # re.split retains each matched code block at an odd-numbered position.
    pattern = r"(^[ \t]*(?:```[^\n]*\n.*?^[ \t]*```|~~~[^\n]*\n.*?^[ \t]*~~~)[ \t]*$)"
    blocks = re.split(pattern, body, flags=re.M | re.S)
    if len(blocks) == 1:
        return split_text(body)

    result = []
    pending = ""
    for index, block in enumerate(blocks):
        is_code = index % 2 == 1
        block = block.strip("\n") if is_code else block.strip()
        if not block:
            continue

        # Group nearby short explanations and examples whenever they fit.
        if len(pending.split()) + len(block.split()) <= CHUNK_SIZE:
            pending = pending + "\n\n" + block if pending else block
            continue

        if pending:
            result.append(pending)
            pending = ""

        if len(block.split()) <= CHUNK_SIZE:
            pending = block
        elif is_code:
            result.extend(split_code(block, CHUNK_SIZE))
        else:
            result.extend(split_text(block))

    if pending:
        result.append(pending)
    return result


def main():
    files = sorted(RAW_DIR.glob("*.md"))
    if not files:
        raise SystemExit("No Markdown files in data/raw. Run backend/download_docs.py first.")

    records = []
    for path in files:
        before = len(records)
        content = path.read_text(encoding="utf-8-sig")
        sections = read_sections(content, path.stem)

        for number, (heading, body) in enumerate(sections, start=1):
            for part, text in enumerate(split_section(body), start=1):
                records.append({
                    "id": f"{path.stem}-{number:03}-{part:03}",
                    "source": path.name,
                    "section": heading,
                    "part": part,
                    "word_count": len(text.split()),
                    "text": text,
                })
        print(f"{path.name}: {len(records) - before} chunks")

    if not records:
        raise SystemExit("No text found. Check the input files before continuing.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # Rebuild instead of appending so a second run won't duplicate chunks.
    temp = OUTPUT.with_suffix(".json.tmp")
    temp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(OUTPUT)
    print(f"\n{len(files)} documents -> {len(records)} chunks")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
