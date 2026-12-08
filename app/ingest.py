"""Document text extraction for uploads (.txt, .md, .pdf)."""

from __future__ import annotations

import io

from pypdf import PdfReader

SUPPORTED = {".txt", ".md", ".markdown", ".pdf"}


class UnsupportedFileError(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in SUPPORTED:
        raise UnsupportedFileError(
            f"Unsupported file type '{suffix or filename}'. Use .txt, .md or .pdf."
        )
    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:  # corrupt / encrypted PDF
            raise UnsupportedFileError(f"Could not read PDF: {exc}") from exc
    else:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("utf-8", errors="replace")
    if not text.strip():
        raise UnsupportedFileError("No extractable text found in the file.")
    return text
