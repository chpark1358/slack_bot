import logging
import re
from dataclasses import dataclass, field

import tiktoken

from src.ingest.extractor import Document, ExtractedImage

logger = logging.getLogger(__name__)

HEADING_PATTERNS = [
    re.compile(r"^#{1,6}\s+", re.MULTILINE),                    # 마크다운 헤딩
    re.compile(r"^\d+\.\d*\.?\s+", re.MULTILINE),               # 번호 매기기 (1. 1.1 1.1.1)
    re.compile(r"^[가-힣]\.\s+", re.MULTILINE),                   # 한글 번호 (가. 나.)
    re.compile(r"^[A-Z][A-Z\s]{4,}$", re.MULTILINE),            # 대문자 제목줄
]


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    embedding: list[float] | None = None


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Chunk]:
    enc = tiktoken.get_encoding("cl100k_base")
    chunks = []
    global_idx = 0

    for doc in documents:
        base_meta = dict(doc.metadata)
        page_image_paths = [img.path for img in doc.images]

        # 이미지 청크 생성
        for img in doc.images:
            if img.description:
                chunks.append(Chunk(
                    text=f"[이미지: {img.source} p.{img.page}]\n{img.description}",
                    metadata={
                        **base_meta,
                        "chunk_index": global_idx,
                        "heading": None,
                        "chunk_type": "image",
                        "image_paths": [img.path],
                    },
                ))
                global_idx += 1

        # 테이블 청크 생성
        for table_md in doc.tables:
            if table_md.strip():
                chunks.append(Chunk(
                    text=table_md,
                    metadata={
                        **base_meta,
                        "chunk_index": global_idx,
                        "heading": None,
                        "chunk_type": "table",
                        "image_paths": [],
                    },
                ))
                global_idx += 1

        # 텍스트 청킹
        if not doc.text.strip():
            continue

        sections = _split_by_headings(doc.text)

        for heading, section_text in sections:
            tokens = enc.encode(section_text)

            if len(tokens) <= chunk_size:
                # 섹션이 chunk_size 이하면 하나의 청크
                chunks.append(Chunk(
                    text=section_text,
                    metadata={
                        **base_meta,
                        "chunk_index": global_idx,
                        "heading": heading,
                        "chunk_type": "text",
                        "image_paths": page_image_paths,
                    },
                ))
                global_idx += 1
            else:
                # 긴 섹션은 토큰 기준 분할 + 오버랩
                sub_chunks = _split_tokens(tokens, chunk_size, chunk_overlap, enc)
                for sub_text in sub_chunks:
                    chunks.append(Chunk(
                        text=sub_text,
                        metadata={
                            **base_meta,
                            "chunk_index": global_idx,
                            "heading": heading,
                            "chunk_type": "text",
                            "image_paths": page_image_paths,
                        },
                    ))
                    global_idx += 1

    logger.info(
        "청킹 완료: %d 청크 (text: %d, image: %d, table: %d)",
        len(chunks),
        sum(1 for c in chunks if c.metadata.get("chunk_type") == "text"),
        sum(1 for c in chunks if c.metadata.get("chunk_type") == "image"),
        sum(1 for c in chunks if c.metadata.get("chunk_type") == "table"),
    )
    return chunks


def _split_by_headings(text: str) -> list[tuple[str | None, str]]:
    split_points = []
    for pattern in HEADING_PATTERNS:
        for match in pattern.finditer(text):
            split_points.append(match.start())

    if not split_points:
        return [(None, text)]

    split_points = sorted(set(split_points))
    sections = []

    # 헤딩 이전 텍스트
    if split_points[0] > 0:
        pre = text[:split_points[0]].strip()
        if pre:
            sections.append((None, pre))

    for i, start in enumerate(split_points):
        end = split_points[i + 1] if i + 1 < len(split_points) else len(text)
        section_text = text[start:end].strip()
        if not section_text:
            continue

        # 첫 줄을 헤딩으로 추출
        first_line_end = section_text.find("\n")
        if first_line_end == -1:
            heading = section_text.strip()
            body = section_text
        else:
            heading = section_text[:first_line_end].strip()
            body = section_text

        sections.append((heading, body))

    return sections if sections else [(None, text)]


def _split_tokens(
    tokens: list[int],
    chunk_size: int,
    overlap: int,
    enc: tiktoken.Encoding,
) -> list[str]:
    results = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        results.append(enc.decode(chunk_tokens))
        if end >= len(tokens):
            break
        start = end - overlap
    return results
