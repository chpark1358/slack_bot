# Step 0: project-setup

## 읽어야 할 파일

- `/CLAUDE.md`
- `/docs/ARCHITECTURE.md`
- `/docs/ADR.md`

## 작업

### 1. 디렉토리 생성

ARCHITECTURE.md의 디렉토리 구조를 그대로 생성한다. 각 패키지에 `__init__.py`를 포함한다.

```
src/
├── ingest/__init__.py
├── search/__init__.py
├── store/__init__.py
├── query/__init__.py
├── bot/__init__.py
├── config.py
└── __init__.py
tests/__init__.py
images/.gitkeep
```

### 2. requirements.txt

```
PyMuPDF>=1.24.0
Pillow>=10.0.0
python-docx>=1.0.0
chromadb>=0.4.0
openai>=1.0.0
rank-bm25>=0.2.2
slack-bolt>=1.18.0
python-dotenv>=1.0.0
tiktoken>=0.5.0
pytest>=7.0.0
```

pytesseract를 포함하지 마라. ADR-004에 따라 GPT-4o Vision으로 대체한다.

### 3. .env.example

```
OPENAI_API_KEY=sk-your-key-here
SLACK_BOT_TOKEN=xoxb-your-token
SLACK_APP_TOKEN=xapp-your-token
CHROMA_PERSIST_DIR=./chroma_db
IMAGES_DIR=./images
BM25_INDEX_PATH=./bm25_index.pkl
LIBREOFFICE_PATH=soffice
```

### 4. src/config.py

```python
class Config:
    # 필수
    OPENAI_API_KEY: str
    SLACK_BOT_TOKEN: str
    SLACK_APP_TOKEN: str

    # 경로 (기본값 있음)
    CHROMA_PERSIST_DIR: str       # "./chroma_db"
    IMAGES_DIR: str               # "./images"
    BM25_INDEX_PATH: str          # "./bm25_index.pkl"
    LIBREOFFICE_PATH: str         # "soffice"

    # 모델 설정
    EMBEDDING_MODEL: str          # "text-embedding-3-small"
    LLM_MODEL: str                # "gpt-4o"
    VISION_MODEL: str             # "gpt-4o"

    # 청킹
    CHUNK_SIZE: int               # 1000 (토큰)
    CHUNK_OVERLAP: int            # 200 (토큰)

    # 검색
    TOP_K: int                    # 5
    BM25_WEIGHT: float            # 0.5 (RRF에서 BM25 가중치)
    VECTOR_WEIGHT: float          # 0.5

    # Slack
    MAX_IMAGES_PER_ANSWER: int    # 3
```

- python-dotenv로 .env를 로드한다.
- 필수 키(OPENAI_API_KEY, SLACK_BOT_TOKEN, SLACK_APP_TOKEN)가 없으면 명확한 에러 메시지와 함께 종료. 단, `ingest` 커맨드에서는 SLACK 키 없이도 동작해야 한다.
- 로깅 설정: `logging.basicConfig`로 INFO 레벨, `%(asctime)s [%(name)s] %(levelname)s: %(message)s` 포맷.

### 5. 시스템 의존성 확인

```python
def check_system_deps() -> dict[str, bool]:
    """LibreOffice 설치 여부를 확인한다. (Tesseract는 사용하지 않음)"""
```

### 6. 테스트

`tests/test_config.py`:
- .env 없이 Config 로드 시 에러 발생 확인
- 기본값이 올바르게 설정되는지 확인
- check_system_deps 반환값 확인

## Acceptance Criteria

```bash
pip install -r requirements.txt
python -m pytest tests/test_config.py -v
```

## 검증 절차

1. 위 AC 커맨드를 실행한다.
2. ARCHITECTURE.md 디렉토리 구조를 따르는가?
3. requirements.txt에 pytesseract가 포함되지 않았는가?
4. 결과에 따라 `phases/0-mvp/index.json`의 step 0을 업데이트한다.

## 금지사항

- 실제 비즈니스 로직을 구현하지 마라. 뼈대만 만든다.
- OpenAI API를 호출하지 마라.
- pytesseract를 설치하거나 import하지 마라.
- 기존 테스트를 깨뜨리지 마라.
