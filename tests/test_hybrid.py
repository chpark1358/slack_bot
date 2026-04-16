import pickle
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.ingest.chunker import Chunk
from src.search.hybrid import BM25Index, hybrid_search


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


class TestBM25Search:
    def test_search_returns_results(self, tmp_path):
        idx = BM25Index(str(tmp_path / "bm25.pkl"))
        chunks = [
            Chunk(text="파이썬 프로그래밍 언어", metadata={"source": "a.pdf", "chunk_type": "text", "chunk_index": 0}),
            Chunk(text="자바 프로그래밍 언어", metadata={"source": "a.pdf", "chunk_type": "text", "chunk_index": 1}),
            Chunk(text="요리 레시피 모음", metadata={"source": "b.pdf", "chunk_type": "text", "chunk_index": 2}),
        ]
        idx.build(chunks)
        results = idx.search("파이썬 프로그래밍", top_k=2)
        assert len(results) <= 2
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        assert results[0][0] == "a.pdf_text_0"

    def test_search_without_build_returns_empty(self, tmp_path):
        idx = BM25Index(str(tmp_path / "bm25.pkl"))
        results = idx.search("검색어")
        assert results == []

    def test_search_empty_index(self, tmp_path):
        idx = BM25Index(str(tmp_path / "bm25.pkl"))
        idx.build([])
        results = idx.search("검색어")
        assert results == []


class TestHybridSearch:
    def _make_deps(self, tmp_path, vector_results, bm25_chunks=None):
        embedder = MagicMock()
        embedder.embed_query.return_value = [0.1] * 8

        store = MagicMock()
        store.query.return_value = vector_results

        bm25 = BM25Index(str(tmp_path / "bm25.pkl"))
        if bm25_chunks:
            bm25.build(bm25_chunks)

        return embedder, store, bm25

    def test_combines_vector_and_bm25(self, tmp_path):
        vector_results = [
            {"id": "a_text_0", "text": "벡터 결과 1", "metadata": {"chunk_type": "text"}, "distance": 0.1},
            {"id": "a_text_1", "text": "벡터 결과 2", "metadata": {"chunk_type": "text"}, "distance": 0.2},
        ]
        chunks = [
            Chunk(text="벡터 결과 1", metadata={"source": "a", "chunk_type": "text", "chunk_index": 0}),
            Chunk(text="BM25 전용 결과", metadata={"source": "a", "chunk_type": "text", "chunk_index": 2}),
        ]
        embedder, store, bm25 = self._make_deps(tmp_path, vector_results, chunks)

        results = hybrid_search("검색어", embedder, store, bm25, top_k=5)
        assert len(results) > 0
        assert all("rrf_score" in r for r in results)
        ids = [r["id"] for r in results]
        assert "a_text_0" in ids

    def test_rrf_score_calculation(self, tmp_path):
        """양쪽 모두 1위인 항목의 RRF = 1/(k+1) + 1/(k+1) = 2/(k+1)."""
        vector_results = [
            {"id": "doc_text_0", "text": "파이썬 프로그래밍", "metadata": {}, "distance": 0.1},
        ]
        # BM25 IDF > 0 되려면 문서 3개 이상, 해당 단어가 일부에만 존재해야 함
        chunks = [
            Chunk(text="파이썬 프로그래밍", metadata={"source": "doc", "chunk_type": "text", "chunk_index": 0}),
            Chunk(text="요리 레시피 모음", metadata={"source": "doc", "chunk_type": "text", "chunk_index": 1}),
            Chunk(text="음악 감상 일기", metadata={"source": "doc", "chunk_type": "text", "chunk_index": 2}),
        ]
        embedder, store, bm25 = self._make_deps(tmp_path, vector_results, chunks)

        results = hybrid_search("파이썬 프로그래밍", embedder, store, bm25, top_k=5, rrf_k=60)
        doc_result = [r for r in results if r["id"] == "doc_text_0"]
        assert len(doc_result) == 1
        expected_score = 2.0 / (60 + 1)
        assert abs(doc_result[0]["rrf_score"] - expected_score) < 0.001

    def test_fallback_without_bm25(self, tmp_path):
        vector_results = [
            {"id": "a_text_0", "text": "결과", "metadata": {}, "distance": 0.1},
        ]
        embedder, store, _ = self._make_deps(tmp_path, vector_results)
        bm25 = BM25Index(str(tmp_path / "bm25.pkl"))

        results = hybrid_search("검색어", embedder, store, bm25, top_k=5)
        assert len(results) == 1
        assert results[0]["id"] == "a_text_0"
        assert "rrf_score" in results[0]
