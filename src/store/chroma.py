import json
import logging

import chromadb

logger = logging.getLogger(__name__)


class ChromaStore:
    def __init__(self, persist_dir: str, collection_name: str = "doc_rag"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        # image_paths(list)를 JSON 문자열로 직렬화
        safe_metas = []
        for m in metadatas:
            m_copy = dict(m)
            if "image_paths" in m_copy and isinstance(m_copy["image_paths"], list):
                m_copy["image_paths"] = json.dumps(m_copy["image_paths"])
            # None 값을 빈 문자열로 (ChromaDB는 None 메타데이터 불허)
            for k, v in m_copy.items():
                if v is None:
                    m_copy[k] = ""
            safe_metas.append(m_copy)

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=safe_metas,
        )

    def query(self, query_embedding: list[float], top_k: int = 10) -> list[dict]:
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        items = []
        if not results["ids"][0]:
            return items

        for i in range(len(results["ids"][0])):
            meta = dict(results["metadatas"][0][i])
            # image_paths JSON 역직렬화
            if "image_paths" in meta and isinstance(meta["image_paths"], str):
                try:
                    meta["image_paths"] = json.loads(meta["image_paths"])
                except json.JSONDecodeError:
                    meta["image_paths"] = []

            items.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": meta,
                "distance": results["distances"][0][i],
            })

        return items

    def get_all_documents(self) -> list[dict]:
        result = self._collection.get(include=["documents", "metadatas"])
        items = []
        for i in range(len(result["ids"])):
            meta = dict(result["metadatas"][i])
            if "image_paths" in meta and isinstance(meta["image_paths"], str):
                try:
                    meta["image_paths"] = json.loads(meta["image_paths"])
                except json.JSONDecodeError:
                    meta["image_paths"] = []
            items.append({
                "id": result["ids"][i],
                "text": result["documents"][i],
                "metadata": meta,
            })
        return items

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaDB 컬렉션 초기화 완료")
