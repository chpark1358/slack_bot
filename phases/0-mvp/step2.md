# Step 2: chunk-embed-store

## 읽어야 할 파일

- `/CLAUDE.md`
- `/docs/ARCHITECTURE.md` (청킹 전략, 하이브리드 검색 섹션 주의 깊게)
- `/docs/ADR.md` (ADR-005: 구조적 청킹, ADR-006: 하이브리드 검색)
- `/src/config.py`
- `/src/ingest/extractor.py` (Step 1 — Document, ExtractedImage 클래스)

이전 step에서 만들어진 코드를 꼼꼼히 읽고 설계 의도를 이해한 뒤 작업하라.

## 작업

구조적 청킹, ChromaDB 래퍼, 임베딩+저장, BM25 인덱스 구축을 구현한다.

### 1. src/ingest/chunker.py — 구조적 청킹

```python
@dataclass
class Chunk:
    text: str
    metadata: dict
    embedding: list[float] | None = None

def chunk_documents(documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Chunk]:
    """Document 리스트를 구조적으로 청킹한다.

    청킹 알고리즘:
    1. 각 Document.text에서 헤딩 패턴을 감지한다:
       - 마크다운: ^#{1,6}\s
       - 번호 매기기: ^\d+\.\d*\s, ^[가-힣]\.\s
       - 대문자/볼드 줄: 전체가 대문자이거나 짧은 줄(< 80자) 뒤에 빈 줄
    2. 헤딩 기준으로 섹션 분할
    3. 각 섹션에 대해:
       - 토큰 수 ≤ chunk_size: 하나의 청크로 유지
       - 토큰 수 > chunk_size: 토큰 기준 분할 + chunk_overlap 오버랩
    4. 헤딩이 없는 문서: 토큰 기준 분할로 폴백
    5. metadata에 추가:
       - "chunk_index": 순번
       - "heading": 해당 섹션의 헤딩 텍스트 (있으면)
       - "chunk_type": "text" | "image" | "table"
       - "image_paths": 이 청크에 연결된 이미지 경로 리스트

    이미지 청크 생성:
    - Document.images에서 description이 있는 각 ExtractedImage에 대해 별도 청크 생성
    - chunk_type: "image"
    - text: "[이미지: {source} p.{page}]\n{description}"
    - image_paths: [해당 이미지 path]

    테이블 청크 생성:
    - Document.tables의 각 마크다운 테이블에 대해 별도 청크 생성
    - chunk_type: "table"
    - text: 마크다운 테이블 그대로

    텍스트 청크의 이미지 연결:
    - 같은 페이지의 이미지 path를 해당 페이지 텍스트 청크의 image_paths에 포함

    tiktoken cl100k_base 인코딩으로 토큰 수를 계산한다.
    빈 텍스트 Document는 건너뛴다 (단, images/tables가 있으면 해당 청크는 생성).
    """
```

### 2. src/store/chroma.py — ChromaDB 래퍼

```python
class ChromaStore:
    """프로젝트 전체에서 단일 컬렉션("doc_rag")만 사용한다."""

    def __init__(self, persist_dir: str, collection_name: str = "doc_rag"): ...
    def add(self, ids: list[str], embeddings: list[list[float]], documents: list[str], metadatas: list[dict]) -> None: ...
    def query(self, query_embedding: list[float], top_k: int = 10) -> list[dict]: ...
    def get_all_documents(self) -> list[dict]:
        """BM25 인덱스 재구축용. 모든 문서의 text와 metadata를 반환."""
    def count(self) -> int: ...
    def reset(self) -> None: ...
```

- id 형식: `"{source}_{chunk_type}_{chunk_index}"`
- query() 반환: `[{"id": str, "text": str, "metadata": dict, "distance": float}]`
- metadatas의 image_paths(list)는 JSON 문자열로 직렬화/역직렬화.
- metadatas의 heading, chunk_type 등 문자열 필드도 저장.

### 3. src/search/embedder.py — OpenAI 임베딩

```python
class Embedder:
    def __init__(self, config: Config): ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """텍스트 리스트를 임베딩. 배치 최대 100개씩. rate limit 재시도."""

    def embed_and_store(self, chunks: list[Chunk], store: ChromaStore) -> int:
        """청크를 임베딩하고 ChromaDB에 저장. 저장 건수 반환."""

    def embed_query(self, query: str) -> list[float]:
        """쿼리 텍스트 1개를 임베딩."""
```

### 4. src/search/hybrid.py — BM25 인덱스 구축 (검색은 Step 3)

이 step에서는 BM25 인덱스 **구축과 저장**만 구현한다. 검색 로직은 Step 3에서 구현한다.

```python
class BM25Index:
    def __init__(self, index_path: str): ...

    def build(self, chunks: list[Chunk]) -> None:
        """청크 텍스트로 BM25 인덱스를 구축한다.
        - 한국어 토큰화: 공백 기준 분할 (MVP에서는 충분)
        - rank_bm25.BM25Okapi 사용
        - chunk_ids도 함께 저장하여 검색 결과에서 ChromaDB 매핑 가능
        """

    def save(self) -> None:
        """pickle로 인덱스를 직렬화하여 저장."""

    def load(self) -> bool:
        """저장된 인덱스를 로드. 없으면 False 반환."""
```

### 5. 테스트

`tests/test_chunker.py`:
- 짧은 텍스트 (청크 1개) 테스트
- 긴 텍스트 (청크 여러 개) + 오버랩 확인
- **헤딩 기반 분할 테스트**: "## 섹션1\n내용\n## 섹션2\n내용" → 섹션별 청크 생성
- **긴 섹션 토큰 분할 폴백**: 한 섹션이 chunk_size 초과 시 분할
- **헤딩 없는 문서 폴백**: 토큰 기준 분할
- **이미지 청크 생성**: Document.images에 description 있는 이미지 → chunk_type="image" 청크 생성
- **테이블 청크 생성**: Document.tables → chunk_type="table" 청크 생성
- **이미지-텍스트 연결**: 같은 페이지 이미지가 텍스트 청크의 image_paths에 포함
- 빈 Document 스킵 (단 images/tables 있으면 해당 청크 생성)

`tests/test_chroma.py`:
- 실제 ChromaDB를 tmp_path에 생성 (mock 금지)
- add, query, count, reset, get_all_documents 테스트
- image_paths JSON 직렬화/역직렬화 확인
- 랜덤 벡터로 테스트 (OpenAI API 호출 안 함)

`tests/test_embedder.py`:
- OpenAI API mock 처리
- embed_and_store가 ChromaStore.add를 올바른 인자로 호출하는지
- 배치 분할 (101개 → 2번 API 호출)

`tests/test_hybrid.py` (이 step에서는 build/save/load만):
- build()가 BM25Okapi 인스턴스를 생성하는지
- save()가 pickle 파일을 생성하는지
- load()가 저장된 인덱스를 복원하는지
- 빈 청크 리스트에 대한 처리

## Acceptance Criteria

```bash
python -m pytest tests/test_chunker.py tests/test_chroma.py tests/test_embedder.py tests/test_hybrid.py -v
```

## 검증 절차

1. 위 AC 커맨드를 실행한다.
2. 아키텍처 체크리스트:
   - chunker.py는 src/ingest/에 있는가?
   - chroma.py는 src/store/에 있는가?
   - embedder.py, hybrid.py는 src/search/에 있는가?
   - 다른 모듈이 chromadb를 직접 import하지 않는가?
   - 청킹이 헤딩 기반으로 동작하는가?
3. 결과에 따라 `phases/0-mvp/index.json`의 step 2를 업데이트한다.

## 금지사항

- Slack, RAG 답변 로직을 넣지 마라.
- ChromaDB 컬렉션을 여러 개 만들지 마라.
- extractor.py를 수정하지 마라. Document/ExtractedImage 클래스를 그대로 사용한다.
- 하이브리드 검색 로직(query 결합)은 이 step에서 구현하지 마라. Step 3에서 한다.
- 기존 테스트를 깨뜨리지 마라.
