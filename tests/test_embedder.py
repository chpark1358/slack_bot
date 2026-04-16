from unittest.mock import MagicMock, patch, call

import pytest

from src.ingest.chunker import Chunk
from src.search.embedder import Embedder, BATCH_SIZE


def _make_config():
    config = MagicMock()
    config.OPENAI_API_KEY = "test-key"
    config.EMBEDDING_MODEL = "text-embedding-3-small"
    return config


def _mock_embedding_response(n: int, dim: int = 8):
    """OpenAI embeddings.create 응답을 모방."""
    resp = MagicMock()
    resp.data = [MagicMock(embedding=[0.1 * i] * dim) for i in range(n)]
    return resp


class TestEmbedTexts:
    @patch("src.search.embedder.OpenAI")
    def test_single_batch(self, mock_openai_cls):
        client = MagicMock()
        mock_openai_cls.return_value = client
        client.embeddings.create.return_value = _mock_embedding_response(3)

        embedder = Embedder(_make_config())
        result = embedder.embed_texts(["a", "b", "c"])
        assert len(result) == 3
        client.embeddings.create.assert_called_once()

    @patch("src.search.embedder.OpenAI")
    def test_batch_split_at_101(self, mock_openai_cls):
        """101개 텍스트 → 2번 API 호출 (100 + 1)."""
        client = MagicMock()
        mock_openai_cls.return_value = client
        client.embeddings.create.side_effect = [
            _mock_embedding_response(100),
            _mock_embedding_response(1),
        ]

        embedder = Embedder(_make_config())
        result = embedder.embed_texts([f"text_{i}" for i in range(101)])
        assert len(result) == 101
        assert client.embeddings.create.call_count == 2


class TestEmbedAndStore:
    @patch("src.search.embedder.OpenAI")
    def test_stores_with_correct_ids(self, mock_openai_cls):
        client = MagicMock()
        mock_openai_cls.return_value = client
        client.embeddings.create.return_value = _mock_embedding_response(2)

        embedder = Embedder(_make_config())
        store = MagicMock()
        chunks = [
            Chunk(text="청크1", metadata={"source": "a.pdf", "chunk_type": "text", "chunk_index": 0}),
            Chunk(text="청크2", metadata={"source": "a.pdf", "chunk_type": "image", "chunk_index": 1}),
        ]

        count = embedder.embed_and_store(chunks, store)
        assert count == 2

        store.add.assert_called_once()
        call_kwargs = store.add.call_args
        assert call_kwargs[1]["ids"] == ["a.pdf_text_0", "a.pdf_image_1"]
        assert call_kwargs[1]["documents"] == ["청크1", "청크2"]

    @patch("src.search.embedder.OpenAI")
    def test_empty_chunks_returns_zero(self, mock_openai_cls):
        client = MagicMock()
        mock_openai_cls.return_value = client

        embedder = Embedder(_make_config())
        store = MagicMock()
        count = embedder.embed_and_store([], store)
        assert count == 0
        store.add.assert_not_called()


class TestEmbedQuery:
    @patch("src.search.embedder.OpenAI")
    def test_returns_single_embedding(self, mock_openai_cls):
        client = MagicMock()
        mock_openai_cls.return_value = client
        client.embeddings.create.return_value = _mock_embedding_response(1)

        embedder = Embedder(_make_config())
        result = embedder.embed_query("검색어")
        assert isinstance(result, list)
        assert len(result) > 0
