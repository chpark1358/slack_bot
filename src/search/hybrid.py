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

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        if self._bm25 is None or not self._chunk_ids:
            return []
        tokenized_query = query.split()
        scores = self._bm25.get_scores(tokenized_query)
        scored = [(self._chunk_ids[i], float(scores[i])) for i in range(len(scores)) if scores[i] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def hybrid_search(
    query: str,
    embedder,
    store,
    bm25: BM25Index,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[dict]:
    # 벡터 검색
    query_embedding = embedder.embed_query(query)
    vector_results = store.query(query_embedding=query_embedding, top_k=top_k * 2)

    # 벡터 결과를 id → dict 매핑
    doc_map: dict[str, dict] = {}
    vector_ranks: dict[str, int] = {}
    for rank, item in enumerate(vector_results, start=1):
        doc_map[item["id"]] = item
        vector_ranks[item["id"]] = rank

    # BM25 검색
    bm25_ranks: dict[str, int] = {}
    if bm25._bm25 is not None:
        bm25_results = bm25.search(query, top_k=top_k * 2)
        for rank, (chunk_id, score) in enumerate(bm25_results, start=1):
            bm25_ranks[chunk_id] = rank

    # RRF 결합
    all_ids = set(vector_ranks.keys()) | set(bm25_ranks.keys())
    rrf_scores: dict[str, float] = {}
    for doc_id in all_ids:
        score = 0.0
        if doc_id in vector_ranks:
            score += 1.0 / (rrf_k + vector_ranks[doc_id])
        if doc_id in bm25_ranks:
            score += 1.0 / (rrf_k + bm25_ranks[doc_id])
        rrf_scores[doc_id] = score

    # 정렬
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]

    results = []
    for doc_id in sorted_ids:
        if doc_id in doc_map:
            item = dict(doc_map[doc_id])
            item.pop("distance", None)
            item["rrf_score"] = rrf_scores[doc_id]
            results.append(item)
        else:
            # BM25에만 있는 결과 — 최소 정보로 포함
            results.append({
                "id": doc_id,
                "text": "",
                "metadata": {},
                "rrf_score": rrf_scores[doc_id],
            })

    logger.info("하이브리드 검색: %d 결과 (벡터 %d, BM25 %d)",
                len(results), len(vector_ranks), len(bm25_ranks))
    return results
