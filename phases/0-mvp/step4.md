# Step 4: slack-bot

## 읽어야 할 파일

- `/CLAUDE.md`
- `/docs/ARCHITECTURE.md`
- `/docs/UI_GUIDE.md` (Slack 메시지 포맷 — 이미지 첨부 포맷 포함)
- `/src/config.py`
- `/src/query/rag.py` (Step 3 — answer() 반환값의 image_paths 확인)
- `/src/store/chroma.py` (Step 2)
- `/src/search/embedder.py` (Step 2)
- `/src/search/hybrid.py` (Step 3)

이전 step에서 만들어진 코드를 꼼꼼히 읽고 설계 의도를 이해한 뒤 작업하라.

## 작업

`src/bot/slack_handler.py`에 Slack 봇 이벤트 핸들러를 구현한다. 텍스트 답변 + 이미지 첨부를 지원한다.

### 1. SlackBot 클래스

```python
class SlackBot:
    def __init__(self, config: Config, rag_engine: RAGEngine): ...

    def start(self) -> None:
        """Slack 봇을 Socket Mode로 시작한다.
        - slack_bolt.App을 SLACK_BOT_TOKEN으로 초기화
        - SocketModeHandler를 SLACK_APP_TOKEN으로 초기화
        - 이벤트 핸들러 등록 후 시작
        """
```

### 2. 이벤트 핸들러

**앱 멘션 핸들러** (`@bot 질문내용`):
1. 멘션 텍스트에서 봇 ID(`<@U...>`) 제거하여 순수 질문 추출
2. 질문이 비어있으면 안내 메시지 전송 후 종료
3. "검색 중..." 임시 메시지 전송 (처리 중임을 알림)
4. `rag_engine.answer(question)` 호출
5. 결과에 따라 응답 포맷팅:
   - `no_result=True`: 경고 메시지 (UI_GUIDE.md 참조)
   - 정상: 답변 + 출처 리스트 + 이미지 안내
6. 임시 메시지를 최종 답변으로 교체 (`chat_update`)
7. `image_paths`가 있으면 thread에 이미지 업로드

**DM 핸들러** (봇에게 직접 메시지):
- 앱 멘션과 동일한 로직으로 처리

### 3. 이미지 업로드

```python
def _upload_images(self, client, channel: str, thread_ts: str, image_paths: list[str]) -> None:
    """이미지 파일들을 Slack thread에 업로드한다.
    - client.files_upload_v2() 사용
    - 파일이 존재하지 않으면 건너뜀
    - 업로드 실패 시 로깅하고 계속 진행 (텍스트 답변은 이미 전송됨)
    - 로깅: 업로드 성공/실패 건수
    """
```

### 4. 응답 포맷팅

```python
def format_response(answer: str, sources: list[dict], has_images: bool) -> str:
    """답변 + 출처 + 이미지 안내를 Slack mrkdwn으로 조합한다.
    - UI_GUIDE.md 포맷을 정확히 따른다.
    - sources에서 중복 제거 (같은 source+page)
    - page 정보가 있으면 포함, 없으면 파일명만
    - heading 정보가 있으면 괄호 안에 표시
    - has_images=True이면 이미지 첨부 안내 문구 추가
    """
```

### 5. 에러 처리

- RAG 엔진 호출 중 예외: ":x: 답변 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요."
- 빈 질문: ":speech_balloon: 질문을 입력해 주세요."
- 이미지 업로드 실패: 로깅만, 텍스트 답변은 정상 전달
- 모든 에러는 logging.error로 기록

### 6. 테스트

`tests/test_slack_handler.py`:
- Slack API 호출을 전부 mock 처리
- 앱 멘션 이벤트 수신 시 rag_engine.answer() 호출 확인
- **이미지 업로드 테스트**: image_paths 있을 때 files_upload_v2 호출 확인
- **이미지 없을 때**: files_upload_v2 미호출 확인
- no_result일 때 경고 메시지 전송 확인
- 빈 질문일 때 안내 메시지 확인
- 예외 발생 시 에러 메시지 전송 확인
- format_response 유닛 테스트:
  - 텍스트만 (sources 있음, 이미지 없음)
  - 텍스트 + 이미지 안내
  - 중복 source 제거
  - heading 포함

## Acceptance Criteria

```bash
python -m pytest tests/test_slack_handler.py -v
```

## 검증 절차

1. 위 AC 커맨드를 실행한다.
2. 아키텍처 체크리스트:
   - slack_handler.py는 src/bot/에 있는가?
   - RAGEngine을 의존성 주입으로 받는가? (직접 생성하지 않는가?)
   - 이미지 업로드가 files_upload_v2를 사용하는가?
   - Slack 토큰을 하드코딩하지 않는가?
3. 결과에 따라 `phases/0-mvp/index.json`의 step 4를 업데이트한다.

## 금지사항

- 문서 로딩, 청킹, 임베딩, 검색 로직을 넣지 마라. RAGEngine.answer()만 호출한다.
- Slack 토큰을 하드코딩하지 마라. Config에서 가져온다.
- 기존 모듈(extractor, chunker, embedder, chroma, hybrid, rag)을 수정하지 마라.
- 기존 테스트를 깨뜨리지 마라.
