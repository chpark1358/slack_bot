import base64
import logging
import time
from pathlib import Path

from openai import OpenAI

logger = logging.getLogger(__name__)

VISION_SYSTEM_PROMPT = (
    "이 이미지는 기술 문서에서 추출되었습니다.\n"
    "이미지의 내용을 한국어로 상세히 설명하세요.\n"
    "다이어그램이면 구성 요소와 관계를, 스크린샷이면 UI 요소와 설정값을,\n"
    "텍스트 이미지면 텍스트 내용을 그대로 옮겨 적으세요."
)


class VisionDescriber:
    def __init__(self, config):
        self._client = OpenAI(api_key=config.OPENAI_API_KEY)
        self._model = config.VISION_MODEL

    def describe(self, image_path: str) -> str:
        path = Path(image_path)
        if not path.exists():
            logger.warning("이미지 파일 없음: %s", image_path)
            return ""

        img_bytes = path.read_bytes()
        b64 = base64.b64encode(img_bytes).decode("utf-8")

        suffix = path.suffix.lower().lstrip(".")
        media_type = {
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "gif": "image/gif",
            "webp": "image/webp",
        }.get(suffix, "image/png")

        for attempt in range(3):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": VISION_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:{media_type};base64,{b64}",
                                        "detail": "high",
                                    },
                                },
                            ],
                        },
                    ],
                    max_tokens=1024,
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                if attempt < 2:
                    wait = 2 ** (attempt + 1)
                    logger.warning("Vision API 재시도 %d/3 (%s초 대기): %s", attempt + 1, wait, e)
                    time.sleep(wait)
                else:
                    logger.error("Vision API 실패: %s — %s", image_path, e)
                    return ""

    def describe_batch(self, documents: list) -> list:
        total = sum(len(d.images) for d in documents)
        described = 0

        for doc in documents:
            for img in doc.images:
                if img.description:
                    continue
                img.description = self.describe(img.path)
                described += 1
                if described % 5 == 0 or described == total:
                    logger.info("이미지 설명 생성: %d/%d", described, total)

        logger.info("이미지 설명 완료: %d개", described)
        return documents
