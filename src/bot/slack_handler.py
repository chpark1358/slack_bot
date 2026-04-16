import logging
import re
from pathlib import Path

from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

logger = logging.getLogger(__name__)


def format_response(answer: str, sources: list[dict], has_images: bool) -> str:
    parts = [answer, "\n---", ":page_facing_up: *출처*"]

    seen = set()
    for s in sources:
        key = (s["source"], s["page"])
        if key in seen:
            continue
        seen.add(key)

        line = f"• {s['source']}"
        if s.get("page"):
            line += f" (p.{s['page']})"
        if s.get("heading"):
            line += f" — {s['heading']}"
        parts.append(line)

    if has_images:
        parts.append("")
        parts.append(":frame_with_picture: *관련 이미지가 첨부됩니다.*")

    return "\n".join(parts)


class SlackBot:
    def __init__(self, config, rag_engine):
        self._config = config
        self._rag_engine = rag_engine
        self._app = App(token=config.SLACK_BOT_TOKEN)
        self._handler = SocketModeHandler(self._app, config.SLACK_APP_TOKEN)

        self._app.event("app_mention")(self._handle_mention)
        self._app.event("message")(self._handle_dm)

    def start(self) -> None:
        logger.info("Slack 봇 시작")
        self._handler.start()

    def _handle_mention(self, event, say, client):
        question = re.sub(r"<@[A-Z0-9]+>", "", event.get("text", "")).strip()
        channel = event["channel"]
        thread_ts = event.get("ts", "")

        if not question:
            say(text=":speech_balloon: 질문을 입력해 주세요.", thread_ts=thread_ts)
            return

        # 처리 중 메시지
        temp = say(text=":hourglass_flowing_sand: 문서를 검색하고 있습니다...", thread_ts=thread_ts)
        temp_ts = temp["ts"]

        try:
            result = self._rag_engine.answer(question)

            if result["no_result"]:
                client.chat_update(
                    channel=channel,
                    ts=temp_ts,
                    text=":warning: 관련 문서를 찾지 못했습니다. 질문을 다시 작성해 주세요.",
                )
                return

            response_text = format_response(
                answer=result["answer"],
                sources=result["sources"],
                has_images=bool(result["image_paths"]),
            )
            client.chat_update(channel=channel, ts=temp_ts, text=response_text)

            if result["image_paths"]:
                self._upload_images(client, channel, temp_ts, result["image_paths"])

        except Exception as e:
            logger.error("답변 생성 오류: %s", e)
            client.chat_update(
                channel=channel,
                ts=temp_ts,
                text=":x: 답변 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.",
            )

    def _handle_dm(self, event, say, client):
        # 봇 자신의 메시지 무시
        if event.get("bot_id"):
            return
        # DM은 멘션 없이 직접 질문
        self._handle_mention(event, say, client)

    def _upload_images(self, client, channel: str, thread_ts: str, image_paths: list[str]) -> None:
        uploaded = 0
        for path_str in image_paths:
            path = Path(path_str)
            if not path.exists():
                logger.warning("이미지 파일 없음: %s", path_str)
                continue
            try:
                client.files_upload_v2(
                    channel=channel,
                    thread_ts=thread_ts,
                    file=str(path),
                    filename=path.name,
                )
                uploaded += 1
            except Exception as e:
                logger.error("이미지 업로드 실패 (%s): %s", path_str, e)

        logger.info("이미지 업로드: %d/%d 성공", uploaded, len(image_paths))
