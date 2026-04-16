from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.query.rag import RAGEngine


def _make_config():
    config = MagicMock()
    config.OPENAI_API_KEY = "test-key"
    config.LLM_MODEL = "gpt-4o"
    config.TOP_K = 5
    config.MAX_IMAGES_PER_ANSWER = 3
    return config


def _make_engine(hybrid_results=None, llm_answer="테스트 답변"):
    config = _make_config()
    store = MagicMock()
    embedder = MagicMock()
    bm25 = MagicMock()

    engine = RAGEngine(config, store, embedder, bm25)

    with patch("src.query.rag.hybrid_search", return_value=hybrid_results or []) as mock_hs, \
         patch("src.query.rag.OpenAI") as mock_openai_cls:
        client = MagicMock()
        mock_openai_cls.return_value = client
        # chat.completions.create 모킹
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content=llm_answer))]
        client.chat.completions.create.return_value = resp
        # OpenAI 클라이언트 직접 교체
        engine._client = client

    return engine, mock_hs


class TestRAGAnswer:
    @patch("src.query.rag.hybrid_search")
    @patch("src.query.rag.OpenAI")
    def test_returns_correct_format(self, mock_openai_cls, mock_hs):
        mock_hs.return_value = [
            {"id": "a_text_0", "text": "내용", "metadata": {"source": "a.pdf", "page": 1, "heading": "섹션1", "chunk_type": "text", "image_paths": []}, "rrf_score": 0.5},
        ]
        client = MagicMock()
        mock_openai_cls.return_value = client
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content="답변입니다"))]
        client.chat.completions.create.return_value = resp

        engine = RAGEngine(_make_config(), MagicMock(), MagicMock(), MagicMock())
        result = engine.answer("질문입니다")

        assert "answer" in result
        assert "sources" in result
        assert "image_paths" in result
        assert "no_result" in result
        assert result["answer"] == "답변입니다"
        assert result["no_result"] is False

    @patch("src.query.rag.hybrid_search")
    @patch("src.query.rag.OpenAI")
    def test_no_result_when_empty_search(self, mock_openai_cls, mock_hs):
        mock_hs.return_value = []
        client = MagicMock()
        mock_openai_cls.return_value = client

        engine = RAGEngine(_make_config(), MagicMock(), MagicMock(), MagicMock())
        result = engine.answer("질문")

        assert result["no_result"] is True
        assert len(result["sources"]) == 0

    @patch("src.query.rag.hybrid_search")
    @patch("src.query.rag.OpenAI")
    def test_sources_extracted(self, mock_openai_cls, mock_hs):
        mock_hs.return_value = [
            {"id": "a_text_0", "text": "내용1", "metadata": {"source": "manual.pdf", "page": 3, "heading": "설정", "chunk_type": "text", "image_paths": []}, "rrf_score": 0.5},
            {"id": "b_text_1", "text": "내용2", "metadata": {"source": "guide.pdf", "page": 7, "heading": None, "chunk_type": "text", "image_paths": []}, "rrf_score": 0.3},
        ]
        client = MagicMock()
        mock_openai_cls.return_value = client
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content="답변"))]
        client.chat.completions.create.return_value = resp

        engine = RAGEngine(_make_config(), MagicMock(), MagicMock(), MagicMock())
        result = engine.answer("질문")

        sources = result["sources"]
        assert len(sources) == 2
        assert sources[0]["source"] == "manual.pdf"
        assert sources[0]["page"] == 3


class TestBuildContext:
    @patch("src.query.rag.OpenAI")
    def test_text_chunk_format(self, mock_openai_cls):
        engine = RAGEngine(_make_config(), MagicMock(), MagicMock(), MagicMock())
        results = [
            {"id": "a_text_0", "text": "텍스트 내용", "metadata": {"source": "a.pdf", "page": 1, "chunk_type": "text"}, "rrf_score": 0.5},
        ]
        ctx = engine._build_context(results)
        assert "[텍스트]" in ctx
        assert "a.pdf" in ctx

    @patch("src.query.rag.OpenAI")
    def test_image_chunk_format(self, mock_openai_cls):
        engine = RAGEngine(_make_config(), MagicMock(), MagicMock(), MagicMock())
        results = [
            {"id": "a_image_0", "text": "[이미지: a.pdf p.1]\n설명", "metadata": {"source": "a.pdf", "page": 1, "chunk_type": "image"}, "rrf_score": 0.5},
        ]
        ctx = engine._build_context(results)
        assert "[이미지 설명]" in ctx

    @patch("src.query.rag.OpenAI")
    def test_table_chunk_format(self, mock_openai_cls):
        engine = RAGEngine(_make_config(), MagicMock(), MagicMock(), MagicMock())
        results = [
            {"id": "a_table_0", "text": "| A | B |", "metadata": {"source": "a.pdf", "page": 2, "chunk_type": "table"}, "rrf_score": 0.5},
        ]
        ctx = engine._build_context(results)
        assert "[테이블]" in ctx


class TestCollectImages:
    @patch("src.query.rag.OpenAI")
    def test_collects_image_paths(self, mock_openai_cls, tmp_path):
        engine = RAGEngine(_make_config(), MagicMock(), MagicMock(), MagicMock())
        # 실제 파일 생성
        img = tmp_path / "a.png"
        img.write_bytes(b"fake")

        results = [
            {"id": "a_image_0", "text": "설명", "metadata": {"image_paths": [str(img)], "chunk_type": "image"}, "rrf_score": 0.5},
        ]
        paths = engine._collect_images(results)
        assert str(img) in paths

    @patch("src.query.rag.OpenAI")
    def test_deduplicates(self, mock_openai_cls, tmp_path):
        engine = RAGEngine(_make_config(), MagicMock(), MagicMock(), MagicMock())
        img = tmp_path / "a.png"
        img.write_bytes(b"fake")

        results = [
            {"id": "a_image_0", "text": "설명1", "metadata": {"image_paths": [str(img)]}, "rrf_score": 0.5},
            {"id": "a_text_1", "text": "텍스트", "metadata": {"image_paths": [str(img)]}, "rrf_score": 0.3},
        ]
        paths = engine._collect_images(results)
        assert len(paths) == 1

    @patch("src.query.rag.OpenAI")
    def test_skips_nonexistent_files(self, mock_openai_cls):
        engine = RAGEngine(_make_config(), MagicMock(), MagicMock(), MagicMock())
        results = [
            {"id": "a_image_0", "text": "설명", "metadata": {"image_paths": ["/nonexistent/x.png"]}, "rrf_score": 0.5},
        ]
        paths = engine._collect_images(results)
        assert len(paths) == 0

    @patch("src.query.rag.OpenAI")
    def test_max_images_limit(self, mock_openai_cls, tmp_path):
        config = _make_config()
        config.MAX_IMAGES_PER_ANSWER = 2
        engine = RAGEngine(config, MagicMock(), MagicMock(), MagicMock())

        imgs = []
        for i in range(5):
            p = tmp_path / f"img_{i}.png"
            p.write_bytes(b"fake")
            imgs.append(str(p))

        results = [
            {"id": f"a_image_{i}", "text": "설명", "metadata": {"image_paths": [imgs[i]]}, "rrf_score": 0.5 - i * 0.1}
            for i in range(5)
        ]
        paths = engine._collect_images(results)
        assert len(paths) == 2
