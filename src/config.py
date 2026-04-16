import logging
import os
import shutil
import subprocess
from pathlib import Path

from dotenv import load_dotenv


def _setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )


_setup_logging()
logger = logging.getLogger(__name__)


class Config:
    def __init__(self, require_slack: bool = True):
        load_dotenv()

        # 필수
        self.OPENAI_API_KEY = self._require("OPENAI_API_KEY")
        if require_slack:
            self.SLACK_BOT_TOKEN = self._require("SLACK_BOT_TOKEN")
            self.SLACK_APP_TOKEN = self._require("SLACK_APP_TOKEN")
        else:
            self.SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN", "")
            self.SLACK_APP_TOKEN = os.getenv("SLACK_APP_TOKEN", "")

        # 경로
        self.CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        self.IMAGES_DIR = os.getenv("IMAGES_DIR", "./images")
        self.BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "./bm25_index.pkl")
        self.LIBREOFFICE_PATH = os.getenv("LIBREOFFICE_PATH", "soffice")

        # 모델
        self.EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
        self.VISION_MODEL = os.getenv("VISION_MODEL", "gpt-4o")

        # 청킹
        self.CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
        self.CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

        # 검색
        self.TOP_K = int(os.getenv("TOP_K", "5"))
        self.BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.5"))
        self.VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "0.5"))

        # Slack
        self.MAX_IMAGES_PER_ANSWER = int(os.getenv("MAX_IMAGES_PER_ANSWER", "3"))

    @staticmethod
    def _require(key: str) -> str:
        value = os.getenv(key)
        if not value:
            raise EnvironmentError(
                f"필수 환경변수 '{key}'가 설정되지 않았습니다. "
                f".env 파일을 확인하세요."
            )
        return value


def check_system_deps() -> dict[str, bool]:
    """LibreOffice 설치 여부를 확인한다."""
    deps = {}
    lo_path = os.getenv("LIBREOFFICE_PATH", "soffice")
    deps["libreoffice"] = shutil.which(lo_path) is not None
    if not deps["libreoffice"]:
        try:
            subprocess.run(
                [lo_path, "--version"],
                capture_output=True, timeout=10,
            )
            deps["libreoffice"] = True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            deps["libreoffice"] = False
    return deps
