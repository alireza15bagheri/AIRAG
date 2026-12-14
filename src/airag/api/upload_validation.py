"""Content validation for uploaded documents (step 11.3).

The extension allowlist and size cap already stop obvious abuse; this module
adds a content check before an upload becomes an ingestion job. PDF and DOCX
files must carry their format signature, and plain-text formats must not look
binary. Validation is cheap (a header read plus a DOCX zip-directory check) and
never loads a model or invokes a loader.

Failures are client errors (``UnsupportedFormatError`` -> HTTP 422); filesystem
failures are ``PipelineError`` (HTTP 500). Callers remove the stored file when
validation fails.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.airag.ingestion.exceptions import PipelineError, UnsupportedFormatError

# Enough for every signature below; BOMs and common binary magics are short.
SNIFF_BYTES = 4096
PDF_MAGIC = b"%PDF-"
ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
DOCX_CONTENT_TYPES = "[Content_Types].xml"
TEXT_EXTENSIONS = frozenset({"md", "txt"})
TEXT_BOMS = (b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")
BINARY_MAGICS = (
    b"%PDF-",
    b"PK\x03\x04",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"\x7fELF",
    b"MZ",
    b"\x1f\x8b",
)


def _read_header(path: Path) -> bytes:
    try:
        with path.open("rb") as source:
            return source.read(SNIFF_BYTES)
    except OSError as exc:
        raise PipelineError(f"Could not read uploaded file {path}: {exc}") from exc


def _mismatch(extension: str, path: Path) -> UnsupportedFormatError:
    return UnsupportedFormatError(
        f"File content does not match the .{extension} format",
        source_path=str(path),
    )


def _validate_pdf(header: bytes, path: Path) -> None:
    if not header.startswith(PDF_MAGIC):
        raise _mismatch("pdf", path)


def _validate_docx(header: bytes, path: Path) -> None:
    if not header.startswith(ZIP_MAGICS):
        raise _mismatch("docx", path)
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
    except (OSError, zipfile.BadZipFile) as exc:
        raise _mismatch("docx", path) from exc
    if DOCX_CONTENT_TYPES not in names:
        raise _mismatch("docx", path)


def _validate_text(header: bytes, path: Path) -> None:
    # UTF-16 text legitimately contains NUL bytes; a BOM distinguishes it from
    # binary payloads. Markdown is decoded as UTF-8 by its loader, so a UTF-16
    # .md file may pass this check and still fail later during ingestion.
    if b"\x00" in header and not header.startswith(TEXT_BOMS):
        raise UnsupportedFormatError(
            "File content is not plain text", source_path=str(path)
        )
    if header.startswith(BINARY_MAGICS):
        raise UnsupportedFormatError(
            "File content is not plain text", source_path=str(path)
        )


def validate_upload_content(path: Path, extension: str) -> None:
    """Verify that a stored upload's bytes match its claimed extension.

    Args:
        path: Stored upload path (already inside ``upload_dir``).
        extension: Lowercase extension without a leading dot.

    Raises:
        UnsupportedFormatError: The content does not match a supported format.
        PipelineError: The file could not be read.
    """
    normalized = extension.strip().lower().lstrip(".")
    header = _read_header(path)
    if normalized == "pdf":
        _validate_pdf(header, path)
    elif normalized == "docx":
        _validate_docx(header, path)
    elif normalized in TEXT_EXTENSIONS:
        _validate_text(header, path)
    else:
        raise UnsupportedFormatError(
            f"No content validator is available for .{normalized or '(none)'} uploads",
            source_path=str(path),
        )


__all__ = [
    "BINARY_MAGICS",
    "DOCX_CONTENT_TYPES",
    "PDF_MAGIC",
    "SNIFF_BYTES",
    "TEXT_BOMS",
    "TEXT_EXTENSIONS",
    "ZIP_MAGICS",
    "validate_upload_content",
]
