# Step 1: doc-extractor

## 읽어야 할 파일

- `/CLAUDE.md`
- `/docs/ARCHITECTURE.md`
- `/docs/ADR.md` (ADR-003: PyMuPDF+LibreOffice, ADR-004: GPT-4o Vision)
- `/src/config.py` (Step 0에서 생성됨)

이전 step에서 만들어진 코드를 꼼꼼히 읽고 설계 의도를 이해한 뒤 작업하라.

## 작업

문서에서 텍스트 + 이미지 + 테이블을 추출하는 모듈 3개를 구현한다.

### 1. 데이터 클래스 (src/ingest/extractor.py 상단)

```python
@dataclass
class ExtractedImage:
    path: str           # images/{uuid}.png
    source: str         # 원본 문서명
    page: int | None    # 페이지 번호
    description: str    # GPT-4o Vision이 생성한 설명 (초기에는 빈 문자열)

@dataclass
class Document:
    text: str
    metadata: dict      # {"source": str, "page": int|None, "type": str}
    images: list[ExtractedImage]
    tables: list[str]   # 마크다운 변환된 테이블
```

### 2. src/ingest/converter.py — 파일 변환

```python
def convert_to_pdf(file_path: Path, output_dir: Path, libreoffice_path: str = "soffice") -> Path:
    """LibreOffice headless로 Word/PPT → PDF 변환.
    - subprocess: soffice --headless --convert-to pdf --outdir {output_dir} {file_path}
    - 이미 PDF이면 변환 없이 원본 반환.
    - LibreOffice 없으면 FileNotFoundError.
    """

def is_convertible(file_path: Path) -> bool:
    """변환 필요한 확장자인지 확인. (.docx, .doc, .pptx, .ppt)"""
```

### 3. src/ingest/extractor.py — PDF 추출 (PyMuPDF)

```python
def extract_pdf(file_path: Path, images_dir: Path) -> list[Document]:
    """PyMuPDF(fitz)로 PDF에서 페이지별로 텍스트 + 이미지 + 테이블을 추출한다.

    페이지별 처리:
    1. page.get_text("text")로 텍스트 추출
    2. page.get_images(full=True)로 이미지 목록 → fitz.Pixmap으로 변환 → images_dir/{uuid}.png 저장
       - 너무 작은 이미지(50x50 미만) 건너뜀 (아이콘/장식)
       - CMYK/기타 색상공간은 RGB로 변환 후 저장
    3. page.find_tables()로 테이블 추출 → 마크다운 문자열로 변환
    4. 빈 페이지(텍스트 < 20자, 이미지 없음, 테이블 없음) 건너뜀

    각 페이지를 Document(text, images, tables)로 반환.
    40MB/180페이지 PDF: 페이지 단위 처리로 메모리 폭발 방지.
    """

def extract_txt(file_path: Path) -> list[Document]:
    """TXT 파일 로드. UTF-8, 실패 시 cp949 폴백. images=[], tables=[]."""

def extract_word_fallback(file_path: Path) -> list[Document]:
    """python-docx로 텍스트만 추출 (LibreOffice 없을 때 폴백). 이미지/테이블 없음."""

def extract_file(file_path: Path, images_dir: Path, config: Config) -> list[Document]:
    """파일 확장자에 따라 적절한 추출기를 호출한다.
    - .pdf → extract_pdf()
    - .docx/.doc → converter → extract_pdf() (폴백: extract_word_fallback)
    - .txt → extract_txt()
    - 미지원 확장자 → ValueError
    """

def extract_directory(dir_path: Path, images_dir: Path, config: Config) -> list[Document]:
    """디렉토리 내 지원 파일을 재귀 탐색하여 모두 추출한다."""
```

### 4. src/ingest/vision.py — 이미지 설명 생성

```python
class VisionDescriber:
    def __init__(self, config: Config): ...

    def describe(self, image_path: str) -> str:
        """GPT-4o Vision으로 이미지를 분석하여 한국어 설명 텍스트를 반환한다.

        시스템 프롬프트:
        "이 이미지는 기술 문서에서 추출되었습니다.
         이미지의 내용을 한국어로 상세히 설명하세요.
         다이어그램이면 구성 요소와 관계를, 스크린샷이면 UI 요소와 설정값을,
         텍스트 이미지면 텍스트 내용을 그대로 옮겨 적으세요."

        - 이미지를 base64로 인코딩하여 API에 전달
        - API 호출 실패 시 빈 문자열 반환 (로깅)
        - rate limit 대비 재시도 (최대 3회, exponential backoff)
        """

    def describe_batch(self, documents: list[Document]) -> list[Document]:
        """Document 리스트의 모든 이미지에 대해 description을 채운다.
        - 이미 description이 있는 이미지는 건너뛴다.
        - 진행 상황을 로깅한다.
        - 원본 Document를 수정하여 반환한다.
        """
```

### 5. 테스트

`tests/test_extractor.py`:
- TXT 파일 로드 (tmp_path로 임시 파일 생성)
- PDF 추출: PyMuPDF로 간단한 테스트 PDF 생성 (텍스트 + 이미지 포함)
  - fitz.open()으로 PDF 생성, page.insert_text()로 텍스트, page.insert_image()로 이미지 삽입
- Document.images에 ExtractedImage가 포함되는지 확인
- 이미지 파일이 images_dir에 실제 저장되는지 확인
- 테이블 추출 테스트 (PyMuPDF의 find_tables)
- 미지원 확장자 ValueError 확인
- extract_directory 테스트

`tests/test_converter.py`:
- LibreOffice 없는 환경에서 FileNotFoundError 확인
- is_convertible 테스트
- 이미 PDF인 경우 변환 없이 반환 확인

`tests/test_vision.py`:
- OpenAI API 호출을 mock 처리
- describe()가 문자열을 반환하는지 확인
- describe_batch()가 Document.images[].description을 채우는지 확인
- API 실패 시 빈 문자열 반환 + 로깅 확인

핵심 규칙:
- 외부 파일에 의존하지 마라. tmp_path 사용.
- LibreOffice 관련 테스트는 설치 여부에 따라 `pytest.mark.skipif` 처리.
- Vision API 테스트는 반드시 mock. 실제 API 호출 금지.

## Acceptance Criteria

```bash
python -m pytest tests/test_extractor.py tests/test_converter.py tests/test_vision.py -v
```

## 검증 절차

1. 위 AC 커맨드를 실행한다.
2. 아키텍처 체크리스트:
   - extractor.py, converter.py, vision.py는 src/ingest/ 안에 있는가?
   - 이 모듈들이 ChromaDB, BM25, Slack을 import하지 않는가?
   - pytesseract를 import하지 않는가? (ADR-004)
3. 결과에 따라 `phases/0-mvp/index.json`의 step 1을 업데이트한다.

## 금지사항

- 임베딩, 검색, Slack 로직을 넣지 마라. 이 step은 추출만 한다.
- ChromaDB를 import하지 마라.
- pytesseract를 import하지 마라. OCR은 vision.py의 GPT-4o Vision이 처리한다.
- 기존 테스트를 깨뜨리지 마라.
