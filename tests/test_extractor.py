from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest

from src.ingest.extractor import (
    Document, ExtractedImage,
    extract_pdf, extract_txt, extract_file, extract_directory,
)


def _create_test_pdf(path: Path, pages: list[str], include_image: bool = False):
    """테스트용 PDF 생성."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        # 20자 임계값을 넘도록 충분한 텍스트 삽입
        full_text = text + " " * max(0, 25 - len(text))
        page.insert_text((50, 100), full_text, fontsize=12)
        if include_image:
            # 100x100 빨간 이미지 삽입 (alpha=0 → RGB only)
            img = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 100, 100), 0)
            img.set_rect(img.irect, (255, 0, 0))
            img_bytes = img.tobytes("png")
            page.insert_image(fitz.Rect(50, 200, 200, 400), stream=img_bytes)
    doc.save(str(path))
    doc.close()


class TestExtractPdf:
    def test_extracts_text_from_pages(self, tmp_path):
        pdf = tmp_path / "test.pdf"
        _create_test_pdf(pdf, [
            "This is page one with enough content to pass the threshold",
            "This is page two with enough content to pass the threshold",
        ])
        docs = extract_pdf(pdf, tmp_path / "images")
        assert len(docs) == 2
        assert "page one" in docs[0].text
        assert docs[0].metadata["source"] == "test.pdf"
        assert docs[0].metadata["page"] == 1
        assert docs[0].metadata["type"] == "pdf"

    def test_extracts_images(self, tmp_path):
        pdf = tmp_path / "test.pdf"
        _create_test_pdf(pdf, ["Page with image and enough text to pass threshold check"], include_image=True)
        images_dir = tmp_path / "images"
        docs = extract_pdf(pdf, images_dir)
        assert len(docs) >= 1
        # 이미지가 추출되었으면 파일이 존재해야 함
        for doc in docs:
            for img in doc.images:
                assert Path(img.path).exists()
                assert img.source == "test.pdf"
                assert img.page == 1

    def test_skips_empty_pages(self, tmp_path):
        pdf = tmp_path / "test.pdf"
        doc = fitz.open()
        doc.new_page()  # 빈 페이지
        page2 = doc.new_page()
        page2.insert_text((50, 100), "Content on page 2 with enough text to pass threshold")
        doc.save(str(pdf))
        doc.close()
        docs = extract_pdf(pdf, tmp_path / "images")
        assert len(docs) == 1
        assert docs[0].metadata["page"] == 2

    def test_returns_documents_type(self, tmp_path):
        pdf = tmp_path / "test.pdf"
        _create_test_pdf(pdf, ["Test content here with enough text for extraction"])
        docs = extract_pdf(pdf, tmp_path / "images")
        assert all(isinstance(d, Document) for d in docs)


class TestExtractTxt:
    def test_utf8_file(self, tmp_path):
        txt = tmp_path / "test.txt"
        txt.write_text("안녕하세요 테스트입니다", encoding="utf-8")
        docs = extract_txt(txt)
        assert len(docs) == 1
        assert "안녕하세요" in docs[0].text
        assert docs[0].metadata["type"] == "txt"

    def test_cp949_fallback(self, tmp_path):
        txt = tmp_path / "test.txt"
        txt.write_bytes("한글 테스트".encode("cp949"))
        docs = extract_txt(txt)
        assert len(docs) == 1
        assert "한글" in docs[0].text

    def test_empty_file_returns_empty(self, tmp_path):
        txt = tmp_path / "test.txt"
        txt.write_text("", encoding="utf-8")
        docs = extract_txt(txt)
        assert len(docs) == 0

    def test_no_images_or_tables(self, tmp_path):
        txt = tmp_path / "test.txt"
        txt.write_text("content", encoding="utf-8")
        docs = extract_txt(txt)
        assert docs[0].images == []
        assert docs[0].tables == []


class TestExtractFile:
    def test_pdf_dispatch(self, tmp_path):
        pdf = tmp_path / "test.pdf"
        _create_test_pdf(pdf, ["Hello this is a test page with enough content"])
        config = MagicMock()
        config.LIBREOFFICE_PATH = "soffice"
        docs = extract_file(pdf, tmp_path / "images", config)
        assert len(docs) >= 1

    def test_txt_dispatch(self, tmp_path):
        txt = tmp_path / "test.txt"
        txt.write_text("Hello", encoding="utf-8")
        config = MagicMock()
        docs = extract_file(txt, tmp_path / "images", config)
        assert len(docs) == 1

    def test_unsupported_raises(self, tmp_path):
        f = tmp_path / "test.xyz"
        f.write_text("data")
        config = MagicMock()
        with pytest.raises(ValueError, match="지원하지 않는"):
            extract_file(f, tmp_path / "images", config)


class TestExtractDirectory:
    def test_finds_and_extracts_files(self, tmp_path):
        (tmp_path / "a.txt").write_text("File A", encoding="utf-8")
        (tmp_path / "b.txt").write_text("File B", encoding="utf-8")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "c.txt").write_text("File C", encoding="utf-8")
        config = MagicMock()
        config.LIBREOFFICE_PATH = "soffice"
        docs = extract_directory(tmp_path, tmp_path / "images", config)
        assert len(docs) == 3
