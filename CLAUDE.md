# 프로젝트: doc-rag

## 기술 스택
- Python 3.11+
- PyMuPDF(fitz) — PDF 텍스트/이미지/테이블 추출
- LibreOffice headless — Word/PPT → PDF 변환
- OpenAI API — text-embedding-3-small(임베딩), gpt-4o(답변), gpt-4o vision(이미지 설명+OCR)
- ChromaDB — 벡터 저장소
- rank-bm25 — 키워드 검색 (하이브리드 검색용)
- slack_bolt — Slack 봇
- tiktoken — 토큰 카운팅

## 아키텍처 규칙
- CRITICAL: 외부 API 호출(OpenAI, Slack)은 src/ 내 전용 모듈에서만 수행. 테스트/스크립트에서 직접 호출 금지.
- CRITICAL: API 키/토큰은 .env에만 저장. 코드에 하드코딩 금지.
- CRITICAL: ChromaDB는 store/chroma.py를 통해서만 접근. 다른 모듈에서 chromadb 직접 import 금지.
- CRITICAL: 환경변수는 config.py를 통해서만 접근. os.environ 직접 사용 금지.
- CRITICAL: 추출 이미지는 images/ 디렉토리에 저장하고 메타데이터로 청크와 연결.
- 컬렉션은 "doc_rag" 하나만 사용. 여러 컬렉션 생성 금지.

## 개발 프로세스
- CRITICAL: TDD — 테스트 먼저 작성 후 구현
- conventional commits (feat:, fix:, docs:, refactor:)

## 명령어
python -m pytest tests/ -v   # 테스트
python main.py ingest <path>  # 문서 투입
python main.py serve          # Slack 봇 실행
