"""Turn a small, trusted document into UTF-8 Markdown for InfraMind's chunker."""

from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

from docx import Document
from docx.table import Table
from pypdf import PdfReader

MAX_BYTES = 5 * 1024 * 1024
MAX_TEXT = 100_000


class DocumentError(ValueError):
    """An input error that can be explained to the person uploading a file."""


def pdf_text(content: bytes) -> str:
    reader = PdfReader(BytesIO(content))
    if reader.is_encrypted:
        raise DocumentError("Please use a PDF without password protection.")
    if len(reader.pages) > 50:
        raise DocumentError("Try a PDF with 50 pages or fewer.")
    parts = []
    for number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            # The existing Markdown parser preserves page headings in citations.
            parts.append(f"## Page {number}\n\n{text}")
    if not parts:
        raise DocumentError("No PDF text found. Scanned pages require OCR first.")
    return "\n\n".join(parts)


def word_text(content: bytes) -> str:
    # Word files are ZIP containers. Check their expanded size before opening.
    with ZipFile(BytesIO(content)) as package:
        if sum(item.file_size for item in package.infolist()) > 25 * 1024 * 1024:
            raise DocumentError("This Word document expands beyond 25 MiB.")
    blocks = []
    for item in Document(BytesIO(content)).iter_inner_content():
        if isinstance(item, Table):
            for row in item.rows:
                blocks.append(" | ".join(cell.text.strip() for cell in row.cells))
        elif item.text.strip():
            blocks.append(item.text.strip())
    return "\n\n".join(blocks)


def read_document(filename: str, content: bytes) -> tuple[str, str]:
    """Return a safe local name and text. Never use an uploaded path as-is."""
    path = Path(filename)
    if "/" in filename or "\\" in filename or not path.suffix:
        raise DocumentError("Provide a filename with an extension, without a path.")
    ext = path.suffix.lower()
    if ext not in {".txt", ".md", ".pdf", ".docx"}:
        raise DocumentError("Supported formats are TXT, MD, PDF and DOCX.")
    if len(content) > MAX_BYTES:
        raise DocumentError("Choose a file no larger than 5 MiB.")
    stem = re.sub(r"[^\w-]+", "-", path.stem.lower()).strip("_-")[:70]
    if not stem:
        raise DocumentError("Choose a filename with letters or digits.")

    try:
        if ext == ".pdf":
            text = pdf_text(content)
        elif ext == ".docx":
            text = word_text(content)
        else:
            text = content.decode("utf-8-sig")
    except DocumentError:
        raise
    except UnicodeDecodeError as exc:
        raise DocumentError("Save your text file as UTF-8 and try again.") from exc
    except Exception as exc:
        # A parser may use several exception types for malformed input.
        raise DocumentError("The file could not be read. Check its format.") from exc

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text or "\x00" in text or not any(c.isalnum() for c in text):
        raise DocumentError("The file has no usable text.")
    if len(text) > MAX_TEXT:
        raise DocumentError("This demo accepts up to 100,000 extracted characters.")
    # Keep uploads separate from filenames managed by download_docs.py.
    return f"upload-{stem}-{ext[1:]}.md", text + "\n"
