# Step 3: rag-engine

## 읽어야 할 파일

- `/CLAUDE.md`
- `/docs/ARCHITECTURE.md` (하이브리드 검색, 데이터 흐름 섹션)
- `/docs/ADR.md` (ADR-006: 하이브리드 검색)
- `/docs/UI_GUIDE.md` (답변 포맷)
- `/src/config.py`
- `/src/store/chroma.py` (Step 2)
- `/src/search/embedder.py` (Step 2)
- `/src/search/hybrid.py` (Step 2 — BM25Index 클래스 확인)
- `/src/ingest/chunker.py` (Step 2 — Chunk, metadata 구조 확인)

이전 step에서 만들어진 코드를 꼼꼼히 읽고 설계 의도를 이해한 뒤 작업하라.

## 작업

하이브리드 검색(벡터+BM25 결합)과 RAG 답변 생성을 구현한다.

### 1. src/search/hybrid.py에 검색 메서드 추가

Step 2에서 만든 BM25Index 클래스에 검색 및 하이브리드 결합 메서드를 추가한다.

```python
# BM25Index 클래스에 추가:

def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
    """BM25로 키워드 검색. (chunk_id, score) 리스트 반환."""

# 모듈 레벨 함수:

def hybrid_search(
    query: str,
    embedder: Embedder,
    store: ChromaStore,
    bm25: BM25Index,
    top_k: int = 5,
    rrf_k: int = 60
) -> list[dict]:
    """벡터 검색과 BM25 검색을 RRF로 결합한다.

    알고리즘:
    1. embedder.embed_query(query) → store.query(vector, top_k=top_k*2)
    2. bm25.search(query, top_k=top_k*2)
    3. RRF 결합:
       - 각 결과의 순위(rank)를 기준으로 점수 계산
       - rrf_score = 1/(rrf_k + rank_vector) + 1/(rrf_k + rank_bm25)
       - 한쪽에만 있는 결과는 해당 쪽 점수만 반영
    4. rrf_score 기준 상위 top_k개 반환

    반환: [{"id": str, "text": str, "metadata": dict, "rrf_score": float}]

    BM25 인덱스가 로드되지 않은 경우: 벡터 검색 결과만 반환 (graceful fallback).
    """
```

### 2. src/query/rag.py — RAG 답변 생성

```python
class RAGEngine:
    def __init__(self, config: Config, store: ChromaStore, embedder: Embedder, bm25: BM25Index): ...

    def answer(self, question: str) -> dict:
        """질문에 대해 문서 기반 답변을 생성한다.

        흐름:
        1. hybrid_search()로 관련 청크 top_k개 검색
        2. 검색 결과가 없거나 최고 점수가 임계값 미달 → no_result
        3. 검색된 청크를 컨텍스트로 조합 (chunk_type별 표시)
        4. OpenAI GPT-4o에 시스템 프롬프트 + 컨텍스트 + 질문 전달
        5. 답변, 출처, 이미지 경로 반환

        반환:
        {
            "answer": str,
            "sources": [{"source": str, "page": int|None, "heading": str|None}],
            "image_paths": [str],   # 최대 MAX_IMAGES_PER_ANSWER개
            "no_result": bool
        }
        """

    def _build_context(self, results: list[dict]) -> str:
        """검색 결과를 LLM 컨텍스트 문자열로 조합한다.
        - chunk_type에 따라 표시: [텍스트], [이미지 설명], [테이블]
        - 출처(source, page) 포함
        """

    def _collect_images(self, results: list[dict]) -> list[str]:
        """검색 결과의 metadata에서 image_paths를 수집한다.
        - 중복 제거
        - 파일 존재 확인 (없으면 제외)
        - MAX_IMAGES_PER_ANSWER 제한
        - 상위 점수 청크의 이미지 우선
        """
```

### 3. 시스템 프롬프트

```
당신은 기술지원 문서 기반 Q&A 어시스턴트입니다.
아래 제공된 문서 조각(컨텍스트)만을 근거로 질문에 답변하세요.

규칙:
- 컨텍스트에 없는 내용은 추측하지 마세요.
- 답변은 한국어로 작성하세요.
- 출처(문서명, 페이지)를 답변에 자연스럽게 포함하세요.
- [이미지 설명] 또는 [테이블] 태그가 있는 컨텍스트를 참조했다면
  "관련 이미지/테이블이 첨부됩니다"라고 안내하세요.
- 정보가 부족하면 "문서에서 관련 정보를 찾지 못했습니다"라고 답하세요.
```

### 4. 테스트

`tests/test_hybrid.py` (Step 2 테스트에 검색 관련 추가):
- BM25Index.search()가 결과를 반환하는지
- hybrid_search()가 벡터+BM25를 결합하는지 (모두 mock)
- RRF 점수 계산 정확성: 두 리스트를 결합하여 올바른 순위 확인
- BM25 인덱스 없을 때 벡터 검색만으로 fallback

`tests/test_rag.py`:
- OpenAI API mock 처리
- hybrid_search mock 처리
- answer()가 올바른 포맷 반환
- **chunk_type별 컨텍스트**: image, table, text 청크가 올바르게 표시
- **이미지 수집**: image_paths 중복 제거, MAX 제한, 파일 존재 확인
- no_result 처리 (검색 결과 없음 / 점수 미달)
- _build_context 유닛 테스트

## Acceptance Criteria

```bash
python -m pytest tests/test_hybrid.py tests/test_rag.py -v
```

## 검증 절차

1. 위 AC 커맨드를 실행한다.
2. 아키텍처 체크리스트:
   - hybrid.py는 src/search/에 있는가?
   - rag.py는 src/query/에 있는가?
   - chromadb를 직접 import하지 않는가? (ChromaStore 통해서만)
   - 하이브리드 검색에서 BM25 fallback이 동작하는가?
3. 결과에 따라 `phases/0-mvp/index.json`의 step 3을 업데이트한다.

## 금지사항

- Slack 관련 코드를 넣지 마라.
- 문서 로딩, 청킹, 임베딩 저장 로직을 넣지 마라. 이미 저장된 데이터를 검색만 한다.
- Step 2의 BM25Index 클래스에서 build/save/load 메서드를 수정하지 마라. search 메서드만 추가.
- 기존 테스트를 깨뜨리지 마라.
