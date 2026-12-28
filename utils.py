"""Document extraction helpers that retain page-level provenance."""

from __future__ import annotations

from pathlib import Path


def extract_pages(file_bytes: bytes, filename: str) -> list[tuple[int, str]]:
    """Return non-empty (one-based page number, text) pairs from PDF or TXT."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        text = file_bytes.decode("utf-8-sig")
        return [(1, text)] if text.strip() else []
    if suffix != ".pdf":
        raise ValueError("Only PDF and TXT documents are supported")

    try:
        import fitz
    except ImportError as error:
        raise RuntimeError(
            "PDF extraction requires PyMuPDF; install requirements.txt"
        ) from error

    pages: list[tuple[int, str]] = []
    with fitz.open(stream=file_bytes, filetype="pdf") as document:
        for index, page in enumerate(document, start=1):
            text = page.get_text("text") or ""
            if text.strip():
                pages.append((index, text))
    return pages
