import pytest
import tiktoken

from src.ingest.chunker import Chunk, chunk_documents, _split_by_headings, _split_tokens
from src.ingest.extractor import Document, ExtractedImage


def _tok_len(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


class TestChunkDocumentsBasic:
    def test_short_text_single_chunk(self):
        docs = [Document(text="짧은 텍스트", metadata={"source": "a.txt"})]
        chunks = chunk_documents(docs, chunk_size=1000)
        text_chunks = [c for c in chunks if c.metadata["chunk_type"] == "text"]
        assert len(text_chunks) == 1
        assert "짧은 텍스트" in text_chunks[0].text

    def test_long_text_multiple_chunks(self):
        # chunk_size=10 토큰 → 여러 청크 생성
        long_text = "단어 " * 200  # 충분히 긴 텍스트
        docs = [Document(text=long_text, metadata={"source": "a.txt"})]
        chunks = chunk_documents(docs, chunk_size=10, chunk_overlap=2)
        text_chunks = [c for c in chunks if c.metadata["chunk_type"] == "text"]
        assert len(text_chunks) > 1

    def test_overlap_between_chunks(self):
        long_text = "word " * 200
        docs = [Document(text=long_text, metadata={"source": "a.txt"})]
        chunks = chunk_documents(docs, chunk_size=20, chunk_overlap=5)
        text_chunks = [c for c in chunks if c.metadata["chunk_type"] == "text"]
        # 오버랩이 있으면 인접 청크 끝/시작에 공통 텍스트 존재
        if len(text_chunks) >= 2:
            words0 = text_chunks[0].text.split()
            words1 = text_chunks[1].text.split()
            # 첫 번째 청크 끝 부분과 두 번째 청크 시작 부분 겹침
            overlap = set(words0[-5:]) & set(words1[:5])
            assert len(overlap) > 0

    def test_empty_document_skipped(self):
        docs = [Document(text="", metadata={"source": "empty.txt"})]
        chunks = chunk_documents(docs)
        assert len(chunks) == 0

    def test_empty_text_but_has_images(self):
        img = ExtractedImage(path="/img/a.png", source="doc.pdf", page=1, description="다이어그램")
        docs = [Document(text="", metadata={"source": "doc.pdf"}, images=[img])]
        chunks = chunk_documents(docs)
        image_chunks = [c for c in chunks if c.metadata["chunk_type"] == "image"]
        assert len(image_chunks) == 1

    def test_empty_text_but_has_tables(self):
        docs = [Document(text="", metadata={"source": "doc.pdf"}, tables=["| A | B |\n|---|---|\n| 1 | 2 |"])]
        chunks = chunk_documents(docs)
        table_chunks = [c for c in chunks if c.metadata["chunk_type"] == "table"]
        assert len(table_chunks) == 1


class TestHeadingSplit:
    def test_markdown_headings(self):
        text = "## 섹션1\n내용1입니다\n## 섹션2\n내용2입니다"
        docs = [Document(text=text, metadata={"source": "a.md"})]
        chunks = chunk_documents(docs, chunk_size=1000)
        text_chunks = [c for c in chunks if c.metadata["chunk_type"] == "text"]
        assert len(text_chunks) == 2
        assert text_chunks[0].metadata["heading"] == "## 섹션1"
        assert text_chunks[1].metadata["heading"] == "## 섹션2"

    def test_numbered_headings(self):
        text = "1. 첫번째\n설명1\n2. 두번째\n설명2"
        docs = [Document(text=text, metadata={"source": "a.txt"})]
        chunks = chunk_documents(docs, chunk_size=1000)
        text_chunks = [c for c in chunks if c.metadata["chunk_type"] == "text"]
        assert len(text_chunks) >= 2

    def test_no_heading_fallback(self):
        text = "헤딩 없는 일반 텍스트가 여기에 있습니다. 그냥 문단입니다."
        docs = [Document(text=text, metadata={"source": "a.txt"})]
        chunks = chunk_documents(docs, chunk_size=1000)
        text_chunks = [c for c in chunks if c.metadata["chunk_type"] == "text"]
        assert len(text_chunks) >= 1
        assert text_chunks[0].metadata["heading"] is None

    def test_long_section_gets_split(self):
        text = "## 긴 섹션\n" + ("내용 " * 500)
        docs = [Document(text=text, metadata={"source": "a.md"})]
        chunks = chunk_documents(docs, chunk_size=20, chunk_overlap=5)
        text_chunks = [c for c in chunks if c.metadata["chunk_type"] == "text"]
        assert len(text_chunks) > 1
        # 모든 서브청크가 같은 heading을 가짐
        for c in text_chunks:
            assert c.metadata["heading"] == "## 긴 섹션"


class TestImageChunks:
    def test_image_chunk_created(self):
        img = ExtractedImage(path="/img/x.png", source="doc.pdf", page=3, description="흐름도 설명")
        docs = [Document(text="텍스트 내용입니다", metadata={"source": "doc.pdf"}, images=[img])]
        chunks = chunk_documents(docs)
        image_chunks = [c for c in chunks if c.metadata["chunk_type"] == "image"]
        assert len(image_chunks) == 1
        assert "[이미지: doc.pdf p.3]" in image_chunks[0].text
        assert "흐름도 설명" in image_chunks[0].text
        assert image_chunks[0].metadata["image_paths"] == ["/img/x.png"]

    def test_image_without_description_skipped(self):
        img = ExtractedImage(path="/img/x.png", source="doc.pdf", page=1, description="")
        docs = [Document(text="내용", metadata={"source": "doc.pdf"}, images=[img])]
        chunks = chunk_documents(docs)
        image_chunks = [c for c in chunks if c.metadata["chunk_type"] == "image"]
        assert len(image_chunks) == 0

    def test_text_chunk_links_page_images(self):
        img = ExtractedImage(path="/img/x.png", source="doc.pdf", page=1, description="설명")
        docs = [Document(text="텍스트 내용입니다", metadata={"source": "doc.pdf"}, images=[img])]
        chunks = chunk_documents(docs)
        text_chunks = [c for c in chunks if c.metadata["chunk_type"] == "text"]
        assert len(text_chunks) >= 1
        assert "/img/x.png" in text_chunks[0].metadata["image_paths"]


class TestTableChunks:
    def test_table_chunk_created(self):
        table_md = "| 이름 | 값 |\n|---|---|\n| A | 1 |"
        docs = [Document(text="텍스트", metadata={"source": "doc.pdf"}, tables=[table_md])]
        chunks = chunk_documents(docs)
        table_chunks = [c for c in chunks if c.metadata["chunk_type"] == "table"]
        assert len(table_chunks) == 1
        assert "| 이름 | 값 |" in table_chunks[0].text

    def test_empty_table_skipped(self):
        docs = [Document(text="텍스트", metadata={"source": "doc.pdf"}, tables=["   "])]
        chunks = chunk_documents(docs)
        table_chunks = [c for c in chunks if c.metadata["chunk_type"] == "table"]
        assert len(table_chunks) == 0


class TestChunkMetadata:
    def test_chunk_index_increments(self):
        docs = [Document(text="## A\n내용\n## B\n내용", metadata={"source": "a.md"})]
        chunks = chunk_documents(docs, chunk_size=1000)
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_source_preserved(self):
        docs = [Document(text="내용", metadata={"source": "test.pdf", "page": 1})]
        chunks = chunk_documents(docs)
        for c in chunks:
            assert c.metadata["source"] == "test.pdf"
