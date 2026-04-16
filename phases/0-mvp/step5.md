# Step 5: cli-integration

## 읽어야 할 파일

- `/CLAUDE.md`
- `/docs/ARCHITECTURE.md`
- `/src/config.py`
- `/src/ingest/extractor.py` (Step 1)
- `/src/ingest/converter.py` (Step 1)
- `/src/ingest/vision.py` (Step 1)
- `/src/ingest/chunker.py` (Step 2)
- `/src/store/chroma.py` (Step 2)
- `/src/search/embedder.py` (Step 2)
- `/src/search/hybrid.py` (Step 2, 3)
- `/src/query/rag.py` (Step 3)
- `/src/bot/slack_handler.py` (Step 4)

이전 step에서 만들어진 모든 코드를 꼼꼼히 읽고 전체 구조를 이해한 뒤 작업하라.

## 작업

`main.py`에 CLI 진입점을 구현한다. 전체 파이프라인을 조합하여 ingest와 serve 서브커맨드를 제공한다.

### 1. main.py — CLI 진입점

argparse로 2개의 서브커맨드를 제공한다:

```
python main.py ingest <path> [--reset]
python main.py serve
```

**ingest 서브커맨드**:
```python
def cmd_ingest(args):
    """문서 투입 파이프라인 전체를 실행한다.

    흐름:
    1. Config 로드 (SLACK 키는 필수가 아님)
    2. --reset이면: ChromaStore.reset() + images/ 비우기 + BM25 인덱스 삭제
    3. extract_file() 또는 extract_directory()로 Document 추출
    4. VisionDescriber.describe_batch()로 이미지 설명 생성
    5. chunk_documents()로 청킹
    6. Embedder.embed_and_store()로 임베딩 + ChromaDB 저장
    7. BM25Index.build() + save()로 키워드 인덱스 구축
    8. 결과 출력

    진행 상황 출력:
    [1/5] Loading files from ./manuals/ ...
          Found 5 files (3 PDF, 1 DOCX, 1 TXT)
          Extracted 127 pages, 45 images, 12 tables
    [2/5] Generating image descriptions (GPT-4o Vision) ...
          Described 45 images
    [3/5] Chunking ...
          Created 1,234 chunks (text: 1,100, image: 45, table: 89)
    [4/5] Embedding and storing (ChromaDB) ...
          Stored 1,234 vectors
    [5/5] Building keyword index (BM25) ...
          Indexed 1,234 chunks
    Done! Total: 1,234 vectors | 45 images | BM25 ready
    """
```

**serve 서브커맨드**:
```python
def cmd_serve(args):
    """Slack 봇을 시작한다.

    흐름:
    1. Config 로드 (SLACK 키 필수)
    2. ChromaStore 초기화
    3. Embedder 초기화
    4. BM25Index 로드 (없으면 경고 로그, ChromaDB에서 재구축)
    5. RAGEngine 초기화
    6. SlackBot 생성 및 start() 호출
    """
```

### 2. BM25 인덱스 자동 복구

serve 시 BM25 인덱스 파일이 없으면:
1. ChromaStore.get_all_documents()로 전체 문서 조회
2. BM25Index.build()로 인덱스 재구축
3. save()로 저장
4. 경고 로그: "BM25 인덱스가 없어 재구축했습니다"

### 3. 에러 처리

- Config 로드 실패: 명확한 에러 메시지 출력 후 exit(1)
- 잘못된 경로: "경로를 찾을 수 없습니다: {path}" 후 exit(1)
- OpenAI API 에러 (ingest 중): 에러 로그 + 현재까지 저장된 건수 출력 후 exit(1)
- ChromaDB 비어있는 상태에서 serve: "먼저 `python main.py ingest`로 문서를 투입하세요" 후 exit(1)

### 4. 테스트

`tests/test_main.py`:
- ingest 서브커맨드가 파이프라인을 올바른 순서로 호출하는지 (전부 mock)
- --reset이 ChromaStore.reset() + images 삭제 + BM25 삭제를 호출하는지
- serve 서브커맨드가 SlackBot.start()를 호출하는지
- 잘못된 경로에 에러 메시지 출력 확인
- BM25 인덱스 자동 복구 테스트

### 5. 전체 통합 확인

모든 기존 테스트가 여전히 통과하는지 확인한다:

```bash
python -m pytest tests/ -v
```

## Acceptance Criteria

```bash
python -m pytest tests/ -v
python main.py ingest --help
python main.py serve --help
```

## 검증 절차

1. 위 AC 커맨드를 실행한다.
2. 아키텍처 체크리스트:
   - main.py가 프로젝트 루트에 있는가?
   - main.py가 비즈니스 로직을 직접 구현하지 않고 모듈 조합만 하는가?
   - 전체 테스트가 통과하는가?
   - ingest 시 SLACK 키 없이도 동작하는가?
3. 결과에 따라 `phases/0-mvp/index.json`의 step 5를 업데이트한다.

## 금지사항

- 기존 모듈의 인터페이스를 변경하지 마라.
- main.py에 비즈니스 로직을 넣지 마라. 조합(wiring)만 한다.
- 기존 테스트를 깨뜨리지 마라.
