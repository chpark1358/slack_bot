from unittest.mock import MagicMock, patch, call

import pytest

from src.bot.slack_handler import SlackBot, format_response


def _make_config():
    config = MagicMock()
    config.SLACK_BOT_TOKEN = "xoxb-test"
    config.SLACK_APP_TOKEN = "xapp-test"
    return config


def _make_rag_engine(answer_result=None):
    engine = MagicMock()
    engine.answer.return_value = answer_result or {
        "answer": "테스트 답변입니다",
        "sources": [{"source": "manual.pdf", "page": 3, "heading": "설정"}],
        "image_paths": [],
        "no_result": False,
    }
    return engine


class TestFormatResponse:
    def test_text_only_with_sources(self):
        result = format_response(
            answer="답변입니다",
            sources=[{"source": "manual.pdf", "page": 3, "heading": "설정"}],
            has_images=False,
        )
        assert "답변입니다" in result
        assert "manual.pdf" in result
        assert "p.3" in result
        assert "이미지" not in result

    def test_text_with_images(self):
        result = format_response(
            answer="답변입니다",
            sources=[{"source": "a.pdf", "page": 1, "heading": None}],
            has_images=True,
        )
        assert "이미지" in result
        assert "첨부" in result

    def test_duplicate_sources_removed(self):
        result = format_response(
            answer="답변",
            sources=[
                {"source": "a.pdf", "page": 1, "heading": None},
                {"source": "a.pdf", "page": 1, "heading": None},
            ],
            has_images=False,
        )
        assert result.count("a.pdf") == 1

    def test_heading_included(self):
        result = format_response(
            answer="답변",
            sources=[{"source": "a.pdf", "page": 2, "heading": "네트워크 설정"}],
            has_images=False,
        )
        assert "네트워크 설정" in result

    def test_no_page(self):
        result = format_response(
            answer="답변",
            sources=[{"source": "guide.txt", "page": None, "heading": None}],
            has_images=False,
        )
        assert "guide.txt" in result


class TestSlackBotMention:
    @patch("src.bot.slack_handler.App")
    @patch("src.bot.slack_handler.SocketModeHandler")
    def test_mention_calls_rag_answer(self, mock_smh, mock_app_cls):
        config = _make_config()
        engine = _make_rag_engine()
        bot = SlackBot(config, engine)

        # 멘션 이벤트 시뮬레이션
        event = {"text": "<@U123> 포트 설정은 어떻게 하나요?", "channel": "C123", "ts": "1234.5678"}
        say = MagicMock()
        client = MagicMock()
        say.return_value = {"ts": "1234.9999"}

        bot._handle_mention(event, say, client)

        engine.answer.assert_called_once_with("포트 설정은 어떻게 하나요?")

    @patch("src.bot.slack_handler.App")
    @patch("src.bot.slack_handler.SocketModeHandler")
    def test_empty_question_sends_guidance(self, mock_smh, mock_app_cls):
        config = _make_config()
        engine = _make_rag_engine()
        bot = SlackBot(config, engine)

        event = {"text": "<@U123>", "channel": "C123", "ts": "1234.5678"}
        say = MagicMock()
        client = MagicMock()

        bot._handle_mention(event, say, client)

        engine.answer.assert_not_called()
        say.assert_called_once()
        assert "질문을 입력" in say.call_args[1].get("text", say.call_args[0][0] if say.call_args[0] else "")

    @patch("src.bot.slack_handler.App")
    @patch("src.bot.slack_handler.SocketModeHandler")
    def test_no_result_sends_warning(self, mock_smh, mock_app_cls):
        config = _make_config()
        engine = _make_rag_engine({
            "answer": "문서에서 관련 정보를 찾지 못했습니다.",
            "sources": [],
            "image_paths": [],
            "no_result": True,
        })
        bot = SlackBot(config, engine)

        event = {"text": "<@U123> 없는 정보", "channel": "C123", "ts": "1234.5678"}
        say = MagicMock()
        say.return_value = {"ts": "1234.9999"}
        client = MagicMock()

        bot._handle_mention(event, say, client)

        # chat_update로 최종 메시지 전송
        client.chat_update.assert_called_once()
        update_text = client.chat_update.call_args[1]["text"]
        assert "찾지 못했" in update_text or "warning" in update_text.lower()

    @patch("src.bot.slack_handler.App")
    @patch("src.bot.slack_handler.SocketModeHandler")
    def test_exception_sends_error_message(self, mock_smh, mock_app_cls):
        config = _make_config()
        engine = MagicMock()
        engine.answer.side_effect = Exception("API 오류")
        bot = SlackBot(config, engine)

        event = {"text": "<@U123> 질문", "channel": "C123", "ts": "1234.5678"}
        say = MagicMock()
        say.return_value = {"ts": "1234.9999"}
        client = MagicMock()

        bot._handle_mention(event, say, client)

        client.chat_update.assert_called_once()
        update_text = client.chat_update.call_args[1]["text"]
        assert "오류" in update_text


class TestSlackBotImages:
    @patch("src.bot.slack_handler.App")
    @patch("src.bot.slack_handler.SocketModeHandler")
    def test_uploads_images_when_present(self, mock_smh, mock_app_cls, tmp_path):
        config = _make_config()
        img = tmp_path / "test.png"
        img.write_bytes(b"fake png")

        engine = _make_rag_engine({
            "answer": "답변",
            "sources": [{"source": "a.pdf", "page": 1, "heading": None}],
            "image_paths": [str(img)],
            "no_result": False,
        })
        bot = SlackBot(config, engine)

        event = {"text": "<@U123> 질문", "channel": "C123", "ts": "1234.5678"}
        say = MagicMock()
        say.return_value = {"ts": "1234.9999"}
        client = MagicMock()

        bot._handle_mention(event, say, client)

        client.files_upload_v2.assert_called_once()

    @patch("src.bot.slack_handler.App")
    @patch("src.bot.slack_handler.SocketModeHandler")
    def test_no_upload_when_no_images(self, mock_smh, mock_app_cls):
        config = _make_config()
        engine = _make_rag_engine()
        bot = SlackBot(config, engine)

        event = {"text": "<@U123> 질문", "channel": "C123", "ts": "1234.5678"}
        say = MagicMock()
        say.return_value = {"ts": "1234.9999"}
        client = MagicMock()

        bot._handle_mention(event, say, client)

        client.files_upload_v2.assert_not_called()
