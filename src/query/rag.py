import logging
from pathlib import Path

from openai import OpenAI

from src.search.hybrid import hybrid_search

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """당신은 기술지원 문서 기반 Q&A 어시스턴트입니다.
아래 제공된 문서 조각(컨텍스트)만을 근거로 질문에 답변하세요.

규칙:
- 컨텍스트에 없는 내용은 추측하지 마세요.
- 답변은 한국어로 작성하세요.
- 출처(문서명, 페이지)를 답변에 자연스럽게 포함하세요.
- [이미지 설명] 또는 [테이블] 태그가 있는 컨텍스트를 참조했다면 "관련 이미지/테이블이 첨부됩니다"라고 안내하세요.
- 정보가 부족하면 "문서에서 관련 정보를 찾지 못했습니다"라고 답하세요."""


class RAGEngine:
    def __init__(self, config, store, embedder, bm25):
        self._config = config
        self._store = store
        self._embedder = embedder
        self._bm25 = bm25
        self._client = OpenAI(api_key=config.OPENAI_API_KEY)

    def answer(self, question: str) -> dict:
        results = hybrid_search(
            query=question,
            embedder=self._embedder,
            store=self._store,
            bm25=self._bm25,
            top_k=self._config.TOP_K,
        )

        if not results:
            return {
                "answer": "문서에서 관련 정보를 찾지 못했습니다.",
                "sources": [],
                "image_paths": [],
                "no_result": True,
            }

        context = self._build_context(results)
        image_paths = self._collect_images(results)

        response = self._client.chat.completions.create(
            model=self._config.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"컨텍스트:\n{context}\n\n질문: {question}"},
            ],
        )
        answer_text = response.choices[0].message.content

        sources = []
        seen = set()
        for r in results:
            meta = r["metadata"]
            source = meta.get("source", "")
            page = meta.get("page")
            heading = meta.get("heading")
            key = (source, page)
            if key not in seen and source:
                seen.add(key)
                sources.append({"source": source, "page": page, "heading": heading})

        logger.info("RAG 답변 생성: %d 출처, %d 이미지", len(sources), len(image_paths))
        return {
            "answer": answer_text,
            "sources": sources,
            "image_paths": image_paths,
            "no_result": False,
        }

    def _build_context(self, results: list[dict]) -> str:
        parts = []
        for r in results:
            meta = r["metadata"]
            chunk_type = meta.get("chunk_type", "text")
            source = meta.get("source", "")
            page = meta.get("page", "")

            if chunk_type == "image":
                tag = "[이미지 설명]"
            elif chunk_type == "table":
                tag = "[테이블]"
            else:
                tag = "[텍스트]"

            header = f"{tag} 출처: {source}"
            if page:
                header += f" (p.{page})"

            parts.append(f"{header}\n{r['text']}")

        return "\n\n---\n\n".join(parts)

    def _collect_images(self, results: list[dict]) -> list[str]:
        seen = set()
        collected = []
        for r in results:
            paths = r["metadata"].get("image_paths", [])
            if isinstance(paths, str):
                paths = [paths] if paths else []
            for p in paths:
                if p not in seen and Path(p).exists():
                    seen.add(p)
                    collected.append(p)
                    if len(collected) >= self._config.MAX_IMAGES_PER_ANSWER:
                        return collected
        return collected
