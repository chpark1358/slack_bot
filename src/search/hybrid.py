import logging
import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class BM25Index:
    def __init__(self, index_path: str):
        self._index_path = Path(index_path)
        self._bm25: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._corpus: list[list[str]] = []

    def build(self, chunks) -> None:
        if not chunks:
            self._bm25 = None
            self._chunk_ids = []
            self._corpus = []
            logger.info("빈 청크 리스트 — BM25 인덱스 미생성")
            return

        self._chunk_ids = []
        self._corpus = []

        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown")
            chunk_type = chunk.metadata.get("chunk_type", "text")
            chunk_index = chunk.metadata.get("chunk_index", 0)
            self._chunk_ids.append(f"{source}_{chunk_type}_{chunk_index}")
            # 한국어: 공백 기준 분할 (MVP)
            self._corpus.append(chunk.text.split())

        self._bm25 = BM25Okapi(self._corpus)
        logger.info("BM25 인덱스 구축: %d 문서", len(self._chunk_ids))

    def save(self) -> None:
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "bm25": self._bm25,
            "chunk_ids": self._chunk_ids,
            "corpus": self._corpus,
        }
        with open(self._index_path, "wb") as f:
            pickle.dump(data, f)
        logger.info("BM25 인덱스 저장: %s", self._index_path)

    def load(self) -> bool:
        if not self._index_path.exists():
            return False
        with open(self._index_path, "rb") as f:
            data = pickle.load(f)
        self._bm25 = data["bm25"]
        self._chunk_ids = data["chunk_ids"]
        self._corpus = data["corpus"]
        logger.info("BM25 인덱스 로드: %d 문서", len(self._chunk_ids))
        return True
