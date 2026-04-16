import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest


class TestCmdIngest:
    @patch("main.BM25Index")
    @patch("main.Embedder")
    @patch("main.ChromaStore")
    @patch("main.chunk_documents")
    @patch("main.VisionDescriber")
    @patch("main.extract_file")
    @patch("main.Config")
    def test_ingest_pipeline_order(
        self, mock_config_cls, mock_extract, mock_vision_cls,
        mock_chunk, mock_chroma_cls, mock_embedder_cls, mock_bm25_cls,
        tmp_path,
    ):
        from main import cmd_ingest

        config = MagicMock()
        config.IMAGES_DIR = str(tmp_path / "images")
        config.CHROMA_PERSIST_DIR = str(tmp_path / "chroma")
        config.BM25_INDEX_PATH = str(tmp_path / "bm25.pkl")
        config.CHUNK_SIZE = 1000
        config.CHUNK_OVERLAP = 200
        mock_config_cls.return_value = config

        doc = MagicMock()
        doc.images = []
        mock_extract.return_value = [doc]
        mock_chunk.return_value = [MagicMock()]

        embedder = MagicMock()
        embedder.embed_and_store.return_value = 1
        mock_embedder_cls.return_value = embedder

        bm25 = MagicMock()
        mock_bm25_cls.return_value = bm25

        store = MagicMock()
        mock_chroma_cls.return_value = store

        vision = MagicMock()
        mock_vision_cls.return_value = vision

        # 파일 경로 생성
        test_file = tmp_path / "test.txt"
        test_file.write_text("test content")

        args = MagicMock()
        args.path = str(test_file)
        args.reset = False

        cmd_ingest(args)

        mock_extract.assert_called_once()
        vision.describe_batch.assert_called_once()
        mock_chunk.assert_called_once()
        embedder.embed_and_store.assert_called_once()
        bm25.build.assert_called_once()
        bm25.save.assert_called_once()

    @patch("main.BM25Index")
    @patch("main.Embedder")
    @patch("main.ChromaStore")
    @patch("main.chunk_documents")
    @patch("main.VisionDescriber")
    @patch("main.extract_file")
    @patch("main.extract_directory")
    @patch("main.Config")
    def test_ingest_directory(
        self, mock_config_cls, mock_extract_dir, mock_extract_file,
        mock_vision_cls, mock_chunk, mock_chroma_cls, mock_embedder_cls, mock_bm25_cls,
        tmp_path,
    ):
        from main import cmd_ingest

        config = MagicMock()
        config.IMAGES_DIR = str(tmp_path / "images")
        config.CHROMA_PERSIST_DIR = str(tmp_path / "chroma")
        config.BM25_INDEX_PATH = str(tmp_path / "bm25.pkl")
        config.CHUNK_SIZE = 1000
        config.CHUNK_OVERLAP = 200
        mock_config_cls.return_value = config

        mock_extract_dir.return_value = [MagicMock(images=[])]
        mock_chunk.return_value = []
        mock_embedder_cls.return_value = MagicMock(embed_and_store=MagicMock(return_value=0))
        mock_bm25_cls.return_value = MagicMock()
        mock_chroma_cls.return_value = MagicMock()
        mock_vision_cls.return_value = MagicMock()

        test_dir = tmp_path / "docs"
        test_dir.mkdir()

        args = MagicMock()
        args.path = str(test_dir)
        args.reset = False

        cmd_ingest(args)

        mock_extract_dir.assert_called_once()
        mock_extract_file.assert_not_called()

    @patch("main.BM25Index")
    @patch("main.Embedder")
    @patch("main.ChromaStore")
    @patch("main.chunk_documents")
    @patch("main.VisionDescriber")
    @patch("main.extract_file")
    @patch("main.Config")
    def test_reset_clears_all(
        self, mock_config_cls, mock_extract, mock_vision_cls,
        mock_chunk, mock_chroma_cls, mock_embedder_cls, mock_bm25_cls,
        tmp_path,
    ):
        from main import cmd_ingest

        config = MagicMock()
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        (images_dir / "old.png").write_bytes(b"fake")
        bm25_path = tmp_path / "bm25.pkl"
        bm25_path.write_bytes(b"fake")

        config.IMAGES_DIR = str(images_dir)
        config.CHROMA_PERSIST_DIR = str(tmp_path / "chroma")
        config.BM25_INDEX_PATH = str(bm25_path)
        config.CHUNK_SIZE = 1000
        config.CHUNK_OVERLAP = 200
        mock_config_cls.return_value = config

        mock_extract.return_value = [MagicMock(images=[])]
        mock_chunk.return_value = []
        mock_embedder_cls.return_value = MagicMock(embed_and_store=MagicMock(return_value=0))
        bm25 = MagicMock()
        mock_bm25_cls.return_value = bm25
        store = MagicMock()
        mock_chroma_cls.return_value = store
        mock_vision_cls.return_value = MagicMock()

        test_file = tmp_path / "test.txt"
        test_file.write_text("content")

        args = MagicMock()
        args.path = str(test_file)
        args.reset = True

        cmd_ingest(args)

        store.reset.assert_called_once()
        assert not bm25_path.exists()

    @patch("main.Config")
    def test_invalid_path_exits(self, mock_config_cls, tmp_path):
        from main import cmd_ingest

        config = MagicMock()
        config.IMAGES_DIR = str(tmp_path / "images")
        config.CHROMA_PERSIST_DIR = str(tmp_path / "chroma")
        config.BM25_INDEX_PATH = str(tmp_path / "bm25.pkl")
        mock_config_cls.return_value = config

        args = MagicMock()
        args.path = "/nonexistent/path"
        args.reset = False

        with pytest.raises(SystemExit):
            cmd_ingest(args)


class TestCmdServe:
    @patch("main.SlackBot")
    @patch("main.RAGEngine")
    @patch("main.BM25Index")
    @patch("main.Embedder")
    @patch("main.ChromaStore")
    @patch("main.Config")
    def test_serve_starts_bot(
        self, mock_config_cls, mock_chroma_cls, mock_embedder_cls,
        mock_bm25_cls, mock_rag_cls, mock_bot_cls,
    ):
        from main import cmd_serve

        config = MagicMock()
        config.CHROMA_PERSIST_DIR = "/tmp/chroma"
        config.BM25_INDEX_PATH = "/tmp/bm25.pkl"
        mock_config_cls.return_value = config

        store = MagicMock()
        store.count.return_value = 10
        mock_chroma_cls.return_value = store

        bm25 = MagicMock()
        bm25.load.return_value = True
        mock_bm25_cls.return_value = bm25

        bot = MagicMock()
        mock_bot_cls.return_value = bot

        args = MagicMock()
        cmd_serve(args)

        bot.start.assert_called_once()

    @patch("main.SlackBot")
    @patch("main.RAGEngine")
    @patch("main.BM25Index")
    @patch("main.Embedder")
    @patch("main.ChromaStore")
    @patch("main.Config")
    def test_bm25_auto_recovery(
        self, mock_config_cls, mock_chroma_cls, mock_embedder_cls,
        mock_bm25_cls, mock_rag_cls, mock_bot_cls,
    ):
        from main import cmd_serve

        config = MagicMock()
        config.CHROMA_PERSIST_DIR = "/tmp/chroma"
        config.BM25_INDEX_PATH = "/tmp/bm25.pkl"
        mock_config_cls.return_value = config

        store = MagicMock()
        store.count.return_value = 5
        store.get_all_documents.return_value = [
            {"id": f"doc_{i}", "text": f"text {i}", "metadata": {"chunk_index": i}}
            for i in range(5)
        ]
        mock_chroma_cls.return_value = store

        bm25 = MagicMock()
        bm25.load.return_value = False  # 인덱스 없음
        mock_bm25_cls.return_value = bm25

        bot = MagicMock()
        mock_bot_cls.return_value = bot

        args = MagicMock()
        cmd_serve(args)

        # 자동 복구
        store.get_all_documents.assert_called_once()
        bm25.build.assert_called_once()
        bm25.save.assert_called_once()
        bot.start.assert_called_once()

    @patch("main.ChromaStore")
    @patch("main.Config")
    def test_empty_db_exits(self, mock_config_cls, mock_chroma_cls):
        from main import cmd_serve

        config = MagicMock()
        config.CHROMA_PERSIST_DIR = "/tmp/chroma"
        config.BM25_INDEX_PATH = "/tmp/bm25.pkl"
        mock_config_cls.return_value = config

        store = MagicMock()
        store.count.return_value = 0
        mock_chroma_cls.return_value = store

        args = MagicMock()
        with pytest.raises(SystemExit):
            cmd_serve(args)
