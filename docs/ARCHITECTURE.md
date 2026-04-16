# 아키텍처

## 디렉토리 구조
```
src/
├── ingest/
│   ├── __init__.py
│   ├── converter.py     # Word/PPT → PDF 변환 (LibreOffice headless)
│   ├── extractor.py     # PDF → 텍스트 + 이미지 + 테이블 추출 (PyMuPDF)
│   ├── vision.py        # 이미지 → 설명 텍스트 생성 (GPT-4o Vision, OCR 겸용)
│   └── chunker.py       # 구조적 청킹 (헤딩 기반 + 토큰 폴백)
├── search/
│   ├── __init__.py
│   ├── embedder.py      # OpenAI 임베딩 (저장용 + 쿼리용)
│   └── hybrid.py        # 하이브리드 검색 (벡터 + BM25 + RRF 결합)
├── store/
│   ├── __init__.py
│   └── chroma.py        # ChromaDB 래퍼
├── query/
│   ├── __init__.py
│   └── rag.py           # RAG 답변 생성 + 이미지 수집
├── bot/
│   ├── __init__.py
│   └── slack_handler.py # Slack 이벤트 핸들러 (텍스트 + 이미지 응답)
├── config.py            # 환경변수 + 설정 + 로깅
└── __init__.py
tests/
├── __init__.py
├── test_config.py
├── test_converter.py
├── test_extractor.py
├── test_vision.py
├── test_chunker.py
├── test_chroma.py
├── test_embedder.py
├── test_hybrid.py
├── test_rag.py
├── test_slack_handler.py
└── test_main.py
images/                  # 추출된 이미지 (gitignored, .gitkeep만 추적)
main.py                  # CLI 진입점 (ingest / serve)
.env                     # 시크릿 (gitignored)
.env.example
requirements.txt
```

## 모듈 책임

| 모듈 | 역할 | 알아야 하는 것 | 몰라야 하는 것 |
|------|------|---------------|---------------|
| converter | 파일 변환 | LibreOffice CLI | 텍스트 추출, 임베딩 |
| extractor | 텍스트+이미지+테이블 추출 | PyMuPDF API | 임베딩, 검색, Slack |
| vision | 이미지 설명 생성+OCR | OpenAI Vision API | 문서 구조, 검색 |
| chunker | 텍스트 분할 | 헤딩 패턴, tiktoken | 임베딩, 검색, Slack |
| embedder | 벡터 생성 | OpenAI Embeddings API | 문서 구조, Slack |
| hybrid | 검색 결합 | ChromaStore, BM25 | 답변 생성, Slack |
| chroma | 벡터 저장/검색 | ChromaDB API | 임베딩 방법, Slack |
| rag | 답변 생성 | OpenAI Chat API | 문서 추출, Slack API |
| slack_handler | 사용자 인터페이스 | Slack Bolt API | 문서 추출, 임베딩 |

## 데이터 흐름

```
[Ingest]
파일 ──→ converter (Word→PDF) ──→ extractor (PyMuPDF)
                                    ├── 텍스트 (페이지별)
                                    ├── 이미지 → vision (GPT-4o) → 설명 텍스트
                                    └── 테이블 → 마크다운 변환
                                          ↓
                                    chunker (헤딩 기반 분할)
                                          ↓
                                    embedder → ChromaDB (벡터 + 메타데이터)
                                            → BM25 인덱스 (키워드)

[Query]
Slack 질문 ──→ hybrid.search()
                ├── embedder.embed_query() → ChromaDB 벡터 검색
                └── BM25 키워드 검색
                ↓ (RRF 결합)
              top-k 청크 ──→ rag.answer()
                              ├── GPT-4o (컨텍스트 + 질문 → 답변)
                              └── 청크 메타데이터에서 image_paths 수집
                              ↓
                            Slack (텍스트 답변 + 이미지 첨부)
```

## 핵심 타입

```python
@dataclass
class ExtractedImage:
    path: str           # images/{uuid}.png
    source: str         # 원본 문서명
    page: int | None    # 페이지 번호
    description: str    # GPT-4o Vision이 생성한 설명 (OCR 포함)

@dataclass
class Document:
    text: str
    metadata: dict      # {"source": str, "page": int|None, "type": str}
    images: list[ExtractedImage]
    tables: list[str]   # 마크다운 변환된 테이블

@dataclass
class Chunk:
    text: str
    metadata: dict      # {"source", "page", "chunk_index", "heading", "image_paths", "chunk_type"}
    embedding: list[float] | None = None
```

## 청킹 전략 (구조적 청킹)

기술 문서의 계층 구조를 보존하는 청킹:

1. 헤딩 패턴 감지: `#`, `##`, 번호 매기기 (`1.`, `1.1.`), 대문자 제목줄
2. 헤딩 기준으로 섹션 분할 → 각 섹션이 1차 청크 후보
3. 섹션 ≤ chunk_size 토큰: 하나의 청크로 유지 (문맥 보존)
4. 섹션 > chunk_size 토큰: 토큰 기준 분할 + 오버랩 (폴백)
5. 이미지 설명(vision output)은 별도 청크로 생성 (chunk_type: "image")
6. 테이블은 마크다운 그대로 별도 청크로 생성 (chunk_type: "table")

## 하이브리드 검색

기술 문서에서 벡터만으로 부족한 이유: "에러코드 0x8004", "포트 443" 같은 정확한 키워드 매칭이 필수.

1. 벡터 검색: ChromaDB (의미 유사도)
2. BM25 검색: rank-bm25 (키워드 정확도)
3. RRF (Reciprocal Rank Fusion): 두 결과를 결합하여 최종 순위 산출
   - score = 1/(k+rank_vector) + 1/(k+rank_bm25), k=60

## 이미지 처리 전략

1. PyMuPDF로 PDF에서 이미지 객체 추출 → images/{uuid}.png 저장
2. GPT-4o Vision API로 각 이미지의 설명 텍스트 생성 (pytesseract 대체)
   - 다이어그램 → 구성 요소와 관계 설명
   - 스크린샷 → UI 요소와 설정값 설명
   - 텍스트 이미지 → OCR 텍스트 추출
3. 이미지 설명을 별도 청크로 임베딩 (chunk_type: "image", image_paths: [경로])
4. 검색 시 이미지 설명 청크가 매칭되면 원본 이미지를 Slack에 첨부

## 상태 관리
- stateless. ChromaDB + BM25 인덱스(pickle)가 영속 스토리지.
- images/ 디렉토리에 이미지 파일 영속.
- --reset 시 ChromaDB + BM25 + images/ 모두 초기화.
