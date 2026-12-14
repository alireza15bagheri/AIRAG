"""Unit tests for upload content validation (step 11.3)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from src.airag.api.upload_validation import validate_upload_content
from src.airag.ingestion.exceptions import PipelineError, UnsupportedFormatError


def make_docx(path: Path, entries: tuple[str, ...] = ("[Content_Types].xml", "word/document.xml")) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name in entries:
            archive.writestr(name, "<xml/>")
    return path


class TestPdfValidation:
    def test_accepts_pdf_signature(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.pdf"
        path.write_bytes(b"%PDF-1.7\nbody")

        validate_upload_content(path, "pdf")

    def test_rejects_non_pdf_content(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.pdf"
        path.write_bytes(b"plain text")

        with pytest.raises(UnsupportedFormatError, match=r"\.pdf"):
            validate_upload_content(path, "pdf")

    def test_rejects_a_pdf_signature_after_leading_junk(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.pdf"
        path.write_bytes(b"junk%PDF-1.7")

        with pytest.raises(UnsupportedFormatError, match=r"\.pdf"):
            validate_upload_content(path, "pdf")

    def test_rejects_empty_content(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.pdf"
        path.write_bytes(b"")

        with pytest.raises(UnsupportedFormatError, match=r"\.pdf"):
            validate_upload_content(path, "pdf")


class TestDocxValidation:
    def test_accepts_a_zip_with_content_types(self, tmp_path: Path) -> None:
        path = make_docx(tmp_path / "doc.docx")

        validate_upload_content(path, "docx")

    def test_rejects_non_zip_content(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.docx"
        path.write_bytes(b"plain text")

        with pytest.raises(UnsupportedFormatError, match=r"\.docx"):
            validate_upload_content(path, "docx")

    def test_rejects_a_zip_without_content_types(self, tmp_path: Path) -> None:
        path = make_docx(tmp_path / "doc.docx", entries=("word/document.xml",))

        with pytest.raises(UnsupportedFormatError, match=r"\.docx"):
            validate_upload_content(path, "docx")

    def test_rejects_a_corrupt_zip(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.docx"
        path.write_bytes(b"PK\x03\x04broken")

        with pytest.raises(UnsupportedFormatError, match=r"\.docx"):
            validate_upload_content(path, "docx")


class TestTextValidation:
    @pytest.mark.parametrize("extension", ["txt", "md"])
    def test_accepts_plain_text(self, tmp_path: Path, extension: str) -> None:
        path = tmp_path / f"notes.{extension}"
        path.write_text("# Notes\n\nhello world\n", encoding="utf-8")

        validate_upload_content(path, extension)

    def test_accepts_utf16_text_with_a_bom(self, tmp_path: Path) -> None:
        path = tmp_path / "notes.txt"
        path.write_bytes("hello".encode("utf-16"))

        validate_upload_content(path, "txt")

    def test_rejects_nul_bytes_without_a_bom(self, tmp_path: Path) -> None:
        path = tmp_path / "notes.txt"
        path.write_bytes(b"hello\x00world")

        with pytest.raises(UnsupportedFormatError, match="not plain text"):
            validate_upload_content(path, "txt")

    @pytest.mark.parametrize(
        "payload",
        [
            b"%PDF-1.7",
            b"PK\x03\x04",
            b"\x89PNG\r\n\x1a\n",
            b"\xff\xd8\xff\xe0",
            b"GIF89a",
            b"\x7fELF",
            b"MZ\x90\x00",
            b"\x1f\x8b\x08",
        ],
    )
    def test_rejects_binary_magic_bytes(self, tmp_path: Path, payload: bytes) -> None:
        path = tmp_path / "notes.txt"
        path.write_bytes(payload + b"rest")

        with pytest.raises(UnsupportedFormatError, match="not plain text"):
            validate_upload_content(path, "txt")


class TestExtensionHandling:
    def test_normalizes_case_and_dots(self, tmp_path: Path) -> None:
        path = tmp_path / "doc.pdf"
        path.write_bytes(b"%PDF-1.7\nbody")

        validate_upload_content(path, " .PDF ")

    def test_rejects_extensions_without_a_validator(self, tmp_path: Path) -> None:
        path = tmp_path / "page.html"
        path.write_text("<html></html>", encoding="utf-8")

        with pytest.raises(UnsupportedFormatError, match="No content validator"):
            validate_upload_content(path, "html")

    def test_read_failure_is_a_pipeline_error(self, tmp_path: Path) -> None:
        with pytest.raises(PipelineError, match="Could not read"):
            validate_upload_content(tmp_path / "missing.txt", "txt")
