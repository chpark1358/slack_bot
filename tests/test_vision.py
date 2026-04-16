from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ingest.extractor import Document, ExtractedImage
from src.ingest.vision import VisionDescriber


@pytest.fixture
def mock_config():
    cfg = MagicMock()
    cfg.OPENAI_API_KEY = "sk-test"
    cfg.VISION_MODEL = "gpt-4o"
    return cfg


@pytest.fixture
def sample_image(tmp_path):
    # 1x1 PNG 파일
    img = tmp_path / "test.png"
    # 최소 유효 PNG
    import struct, zlib
    def create_png():
        sig = b'\x89PNG\r\n\x1a\n'
        ihdr_data = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
        ihdr_crc = zlib.crc32(b'IHDR' + ihdr_data)
        ihdr = struct.pack('>I', 13) + b'IHDR' + ihdr_data + struct.pack('>I', ihdr_crc)
        raw = b'\x00\x00\x00\x00'  # filter + RGB
        idat_data = zlib.compress(raw)
        idat_crc = zlib.crc32(b'IDAT' + idat_data)
        idat = struct.pack('>I', len(idat_data)) + b'IDAT' + idat_data + struct.pack('>I', idat_crc)
        iend_crc = zlib.crc32(b'IEND')
        iend = struct.pack('>I', 0) + b'IEND' + struct.pack('>I', iend_crc)
        return sig + ihdr + idat + iend
    img.write_bytes(create_png())
    return str(img)


class TestVisionDescriber:
    @patch("src.ingest.vision.OpenAI")
    def test_describe_returns_string(self, mock_openai_cls, mock_config, sample_image):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "테스트 이미지 설명"
        mock_client.chat.completions.create.return_value = mock_response

        describer = VisionDescriber(mock_config)
        result = describer.describe(sample_image)

        assert result == "테스트 이미지 설명"
        mock_client.chat.completions.create.assert_called_once()

    @patch("src.ingest.vision.OpenAI")
    def test_describe_missing_file_returns_empty(self, mock_openai_cls, mock_config):
        mock_openai_cls.return_value = MagicMock()
        describer = VisionDescriber(mock_config)
        result = describer.describe("/nonexistent/image.png")
        assert result == ""

    @patch("src.ingest.vision.OpenAI")
    def test_describe_api_failure_returns_empty(self, mock_openai_cls, mock_config, sample_image):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception("API Error")

        describer = VisionDescriber(mock_config)
        with patch("time.sleep"):
            result = describer.describe(sample_image)
        assert result == ""

    @patch("src.ingest.vision.OpenAI")
    def test_describe_batch_fills_descriptions(self, mock_openai_cls, mock_config, sample_image):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "이미지 설명입니다"
        mock_client.chat.completions.create.return_value = mock_response

        img = ExtractedImage(path=sample_image, source="test.pdf", page=1, description="")
        doc = Document(text="test", metadata={}, images=[img])

        describer = VisionDescriber(mock_config)
        result = describer.describe_batch([doc])

        assert result[0].images[0].description == "이미지 설명입니다"

    @patch("src.ingest.vision.OpenAI")
    def test_describe_batch_skips_existing(self, mock_openai_cls, mock_config, sample_image):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        img = ExtractedImage(path=sample_image, source="test.pdf", page=1, description="이미 있음")
        doc = Document(text="test", metadata={}, images=[img])

        describer = VisionDescriber(mock_config)
        describer.describe_batch([doc])

        mock_client.chat.completions.create.assert_not_called()
