import json
import random

import pytest

from src.store.chroma import ChromaStore


def _rand_embedding(dim: int = 128) -> list[float]:
    return [random.random() for _ in range(dim)]


@pytest.fixture
def store(tmp_path):
    return ChromaStore(persist_dir=str(tmp_path / "chroma_test"))


class TestChromaAdd:
    def test_add_single(self, store):
        store.add(
            ids=["doc_text_0"],
            embeddings=[_rand_embedding()],
            documents=["테스트 문서"],
            metadatas=[{"source": "a.pdf", "chunk_type": "text", "image_paths": []}],
        )
        assert store.count() == 1

    def test_add_multiple(self, store):
        n = 5
        store.add(
            ids=[f"doc_text_{i}" for i in range(n)],
            embeddings=[_rand_embedding() for _ in range(n)],
            documents=[f"문서 {i}" for i in range(n)],
            metadatas=[{"source": "a.pdf", "chunk_type": "text", "image_paths": []} for _ in range(n)],
        )
        assert store.count() == n


class TestChromaQuery:
    def test_query_returns_results(self, store):
        emb = _rand_embedding()
        store.add(
            ids=["doc_text_0"],
            embeddings=[emb],
            documents=["검색 대상 문서"],
            metadatas=[{"source": "a.pdf", "chunk_type": "text", "image_paths": []}],
        )
        results = store.query(query_embedding=emb, top_k=5)
        assert len(results) == 1
        assert results[0]["id"] == "doc_text_0"
        assert results[0]["text"] == "검색 대상 문서"
        assert "distance" in results[0]

    def test_query_empty_collection(self, store):
        results = store.query(query_embedding=_rand_embedding(), top_k=5)
        assert results == []

    def test_query_top_k(self, store):
        n = 10
        store.add(
            ids=[f"doc_text_{i}" for i in range(n)],
            embeddings=[_rand_embedding() for _ in range(n)],
            documents=[f"문서 {i}" for i in range(n)],
            metadatas=[{"source": "a.pdf", "chunk_type": "text", "image_paths": []} for _ in range(n)],
        )
        results = store.query(query_embedding=_rand_embedding(), top_k=3)
        assert len(results) == 3


class TestChromaImagePaths:
    def test_image_paths_serialization(self, store):
        paths = ["/img/a.png", "/img/b.png"]
        store.add(
            ids=["doc_image_0"],
            embeddings=[_rand_embedding()],
            documents=["이미지 문서"],
            metadatas=[{"source": "a.pdf", "chunk_type": "image", "image_paths": paths}],
        )
        results = store.query(query_embedding=_rand_embedding(), top_k=1)
        # 역직렬화된 image_paths가 리스트로 복원되는지
        assert isinstance(results[0]["metadata"]["image_paths"], list)
        assert results[0]["metadata"]["image_paths"] == paths

    def test_none_metadata_handled(self, store):
        store.add(
            ids=["doc_text_0"],
            embeddings=[_rand_embedding()],
            documents=["문서"],
            metadatas=[{"source": "a.pdf", "heading": None, "chunk_type": "text", "image_paths": []}],
        )
        assert store.count() == 1


class TestChromaGetAll:
    def test_get_all_documents(self, store):
        n = 3
        store.add(
            ids=[f"doc_text_{i}" for i in range(n)],
            embeddings=[_rand_embedding() for _ in range(n)],
            documents=[f"문서 {i}" for i in range(n)],
            metadatas=[{"source": "a.pdf", "chunk_type": "text", "image_paths": ["/img/x.png"]} for _ in range(n)],
        )
        all_docs = store.get_all_documents()
        assert len(all_docs) == n
        for doc in all_docs:
            assert "id" in doc
            assert "text" in doc
            assert "metadata" in doc
            assert isinstance(doc["metadata"]["image_paths"], list)


class TestChromaReset:
    def test_reset_clears_collection(self, store):
        store.add(
            ids=["doc_text_0"],
            embeddings=[_rand_embedding()],
            documents=["문서"],
            metadatas=[{"source": "a.pdf", "chunk_type": "text", "image_paths": []}],
        )
        assert store.count() == 1
        store.reset()
        assert store.count() == 0


class TestChromaCount:
    def test_count_empty(self, store):
        assert store.count() == 0

    def test_count_after_add(self, store):
        store.add(
            ids=["a", "b"],
            embeddings=[_rand_embedding(), _rand_embedding()],
            documents=["x", "y"],
            metadatas=[{"chunk_type": "text", "image_paths": []}, {"chunk_type": "text", "image_paths": []}],
        )
        assert store.count() == 2
