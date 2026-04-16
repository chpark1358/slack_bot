import pickle
from pathlib import Path

import pytest

from src.ingest.chunker import Chunk
from src.search.hybrid import BM25Index


class TestBM25Build:
    def test_build_creates_index(self, tmp_path):
        idx = BM25Index(str(tmp_path / "bm25.pkl"))
        chunks = [
            Chunk(text="안녕하세요 세계", metadata={"chunk_index": 0}),
            Chunk(text="파이썬 프로그래밍", metadata={"chunk_index": 1}),
        ]
        idx.build(chunks)
        assert idx._bm25 is not None
        assert len(idx._chunk_ids) == 2

    def test_build_stores_chunk_ids(self, tmp_path):
        idx = BM25Index(str(tmp_path / "bm25.pkl"))
        chunks = [
            Chunk(text="문서 검색", metadata={"source": "a.pdf", "chunk_type": "text", "chunk_index": 0}),
            Chunk(text="벡터 임베딩", metadata={"source": "a.pdf", "chunk_type": "text", "chunk_index": 1}),
        ]
        idx.build(chunks)
        assert idx._chunk_ids == ["a.pdf_text_0", "a.pdf_text_1"]

    def test_build_empty_chunks(self, tmp_path):
        idx = BM25Index(str(tmp_path / "bm25.pkl"))
        idx.build([])
        assert idx._bm25 is None
        assert idx._chunk_ids == []


class TestBM25SaveLoad:
    def test_save_creates_file(self, tmp_path):
        path = tmp_path / "bm25.pkl"
        idx = BM25Index(str(path))
        idx.build([
            Chunk(text="테스트 문서", metadata={"chunk_index": 0}),
        ])
        idx.save()
        assert path.exists()

    def test_load_restores_index(self, tmp_path):
        path = tmp_path / "bm25.pkl"
        idx = BM25Index(str(path))
        chunks = [
            Chunk(text="검색 엔진 테스트", metadata={"chunk_index": 0}),
            Chunk(text="하이브리드 검색", metadata={"chunk_index": 1}),
        ]
        idx.build(chunks)
        idx.save()

        idx2 = BM25Index(str(path))
        loaded = idx2.load()
        assert loaded is True
        assert len(idx2._chunk_ids) == 2
        assert idx2._bm25 is not None

    def test_load_returns_false_when_no_file(self, tmp_path):
        path = tmp_path / "nonexistent.pkl"
        idx = BM25Index(str(path))
        loaded = idx.load()
        assert loaded is False
        assert idx._bm25 is None

    def test_save_empty_index(self, tmp_path):
        path = tmp_path / "bm25.pkl"
        idx = BM25Index(str(path))
        idx.build([])
        idx.save()
        assert path.exists()

        idx2 = BM25Index(str(path))
        loaded = idx2.load()
        assert loaded is True
