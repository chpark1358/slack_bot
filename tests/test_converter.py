from pathlib import Path

import pytest

from src.ingest.converter import convert_to_pdf, is_convertible


class TestIsConvertible:
    def test_docx(self, tmp_path):
        assert is_convertible(tmp_path / "test.docx") is True

    def test_doc(self, tmp_path):
        assert is_convertible(tmp_path / "test.doc") is True

    def test_pptx(self, tmp_path):
        assert is_convertible(tmp_path / "test.pptx") is True

    def test_pdf_not_convertible(self, tmp_path):
        assert is_convertible(tmp_path / "test.pdf") is False

    def test_txt_not_convertible(self, tmp_path):
        assert is_convertible(tmp_path / "test.txt") is False


class TestConvertToPdf:
    def test_pdf_returns_same_path(self, tmp_path):
        pdf = tmp_path / "test.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        result = convert_to_pdf(pdf, tmp_path / "out")
        assert result == pdf

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="파일을 찾을 수 없습니다"):
            convert_to_pdf(tmp_path / "nonexistent.docx", tmp_path / "out")

    def test_missing_libreoffice_raises(self, tmp_path):
        docx = tmp_path / "test.docx"
        docx.write_bytes(b"fake docx")
        with pytest.raises(FileNotFoundError, match="LibreOffice"):
            convert_to_pdf(docx, tmp_path / "out", libreoffice_path="nonexistent_soffice_binary")
