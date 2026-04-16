import os
import pytest
from unittest.mock import patch


class TestConfig:
    def test_missing_openai_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            from src.config import Config
            with pytest.raises(EnvironmentError, match="OPENAI_API_KEY"):
                Config(require_slack=False)

    def test_missing_slack_token_raises_when_required(self, tmp_path):
        env = {"OPENAI_API_KEY": "sk-test"}
        with patch.dict(os.environ, env, clear=True):
            from src.config import Config
            with pytest.raises(EnvironmentError, match="SLACK_BOT_TOKEN"):
                Config(require_slack=True)

    def test_defaults_set_correctly(self):
        env = {
            "OPENAI_API_KEY": "sk-test",
            "SLACK_BOT_TOKEN": "xoxb-test",
            "SLACK_APP_TOKEN": "xapp-test",
        }
        with patch.dict(os.environ, env, clear=True):
            from src.config import Config
            cfg = Config()
            assert cfg.CHROMA_PERSIST_DIR == "./chroma_db"
            assert cfg.IMAGES_DIR == "./images"
            assert cfg.BM25_INDEX_PATH == "./bm25_index.pkl"
            assert cfg.LIBREOFFICE_PATH == "soffice"
            assert cfg.EMBEDDING_MODEL == "text-embedding-3-small"
            assert cfg.LLM_MODEL == "gpt-4o"
            assert cfg.VISION_MODEL == "gpt-4o"
            assert cfg.CHUNK_SIZE == 1000
            assert cfg.CHUNK_OVERLAP == 200
            assert cfg.TOP_K == 5
            assert cfg.MAX_IMAGES_PER_ANSWER == 3

    def test_require_slack_false_skips_slack_keys(self):
        env = {"OPENAI_API_KEY": "sk-test"}
        with patch.dict(os.environ, env, clear=True):
            from src.config import Config
            cfg = Config(require_slack=False)
            assert cfg.SLACK_BOT_TOKEN == ""
            assert cfg.SLACK_APP_TOKEN == ""

    def test_custom_env_values(self):
        env = {
            "OPENAI_API_KEY": "sk-custom",
            "SLACK_BOT_TOKEN": "xoxb-custom",
            "SLACK_APP_TOKEN": "xapp-custom",
            "CHUNK_SIZE": "500",
            "TOP_K": "10",
            "MAX_IMAGES_PER_ANSWER": "5",
        }
        with patch.dict(os.environ, env, clear=True):
            from src.config import Config
            cfg = Config()
            assert cfg.OPENAI_API_KEY == "sk-custom"
            assert cfg.CHUNK_SIZE == 500
            assert cfg.TOP_K == 10
            assert cfg.MAX_IMAGES_PER_ANSWER == 5


class TestCheckSystemDeps:
    def test_returns_dict(self):
        from src.config import check_system_deps
        result = check_system_deps()
        assert isinstance(result, dict)
        assert "libreoffice" in result
        assert isinstance(result["libreoffice"], bool)
