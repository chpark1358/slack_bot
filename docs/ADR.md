# Architecture Decision Records

## 철학
MVP 속도 최우선. 로컬 동작. 외부 의존성은 검증된 것만.

---

### ADR-001: ChromaDB
**결정**: 벡터 DB로 ChromaDB를 사용한다.
**이유**: 로컬 설치만으로 동작, 무료, Python 네이티브. 수만 건에서 충분한 성능.
**트레이드오프**: 수백만 건 확장 시 Pinecone 등으로 교체 필요. store/chroma.py 래퍼로 격리하여 교체 비용 최소화.

### ADR-002: OpenAI 통합 (임베딩 + 답변 + Vision)
**결정**: 임베딩(text-embedding-3-small), 답변(gpt-4o), 이미지 설명(gpt-4o vision)을 모두 OpenAI로 통합한다.
**이유**: 사용자가 OpenAI API 키 보유. 단일 프로바이더로 관리 단순화. Vision API로 pytesseract를 완전히 대체하여 시스템 의존성(Tesseract 바이너리) 제거.
**트레이드오프**: OpenAI API 비용 발생. 이미지 설명 생성은 ingest 시 1회만 실행되므로 비용 제한적 (이미지 45개 기준 ~$1-3).

### ADR-003: PyMuPDF + LibreOffice headless
**결정**: PDF 처리는 PyMuPDF(fitz), Word/PPT는 LibreOffice headless로 PDF 변환 후 PyMuPDF로 통합 처리한다.
**이유**: PyMuPDF는 텍스트+이미지+테이블을 동시에 추출할 수 있는 유일한 무료 라이브러리. LibreOffice는 Word→PDF 변환 품질 최우수.
**트레이드오프**: LibreOffice는 시스템 설치 필요. Word 직접 파싱(python-docx) 폴백 제공.

### ADR-004: 이미지 설명에 GPT-4o Vision (pytesseract 대체)
**결정**: 이미지에서 텍스트를 추출하거나 내용을 설명할 때 GPT-4o Vision API를 사용한다. pytesseract는 사용하지 않는다.
**이유**: (1) Tesseract 바이너리 설치 불필요 → 배포 단순화 (2) 한국어 OCR 정확도가 pytesseract보다 압도적 (3) OCR뿐 아니라 다이어그램/스크린샷의 의미까지 설명 가능 → 검색 품질 대폭 향상.
**트레이드오프**: API 비용 발생. 오프라인 동작 불가. Ingest 시간 증가 (이미지당 ~2-3초).

### ADR-005: 구조적 청킹 (헤딩 기반)
**결정**: 고정 토큰 청킹 대신, 문서의 헤딩/섹션 구조를 감지하여 분할한다. 긴 섹션만 토큰 기준으로 재분할한다.
**이유**: 기술 문서는 계층 구조가 명확. 섹션 단위로 청킹하면 문맥이 보존되어 검색 정확도가 높아진다.
**트레이드오프**: 헤딩 패턴 감지 로직이 필요. 구조가 없는 문서(plain text)에서는 토큰 기반으로 폴백.

### ADR-006: 하이브리드 검색 (벡터 + BM25)
**결정**: ChromaDB 벡터 검색과 BM25 키워드 검색을 RRF(Reciprocal Rank Fusion)로 결합한다.
**이유**: 기술 문서에서 "에러코드 0x8004", "포트 443", "v2.1.3" 같은 정확한 키워드 매칭은 벡터 검색으로 불가능. BM25를 병행하면 키워드 정확도와 의미 유사도를 모두 확보.
**트레이드오프**: BM25 인덱스를 별도 관리(pickle 직렬화). rank-bm25 라이브러리 의존성 추가. 인덱스 재구축은 수천 청크 기준 <1초로 무시 가능.

### ADR-007: 이미지 파일시스템 저장 + 메타데이터 연결
**결정**: 추출 이미지는 images/에 파일 저장, ChromaDB 메타데이터에 경로 기록.
**이유**: 이미지를 DB에 저장하면 성능 저하. 파일시스템이 이미지 I/O에 최적.
**트레이드오프**: 파일시스템 관리 필요. 이미지 자체의 시맨틱 검색은 불가하지만, Vision API 설명 텍스트를 통해 간접 검색.
