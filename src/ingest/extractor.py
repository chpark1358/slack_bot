import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class ExtractedImage:
    path: str
    source: str
    page: int | None
    description: str = ""


@dataclass
class Document:
    text: str
    metadata: dict
    images: list[ExtractedImage] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)


def extract_pdf(file_path: Path, images_dir: Path) -> list[Document]:
    file_path = Path(file_path)
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    documents = []
    doc = fitz.open(str(file_path))

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]

            # 텍스트 추출
            text = page.get_text("text").strip()

            # 이미지 추출
            images = []
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    if not base_image:
                        continue

                    width = base_image.get("width", 0)
                    height = base_image.get("height", 0)
                    if width < 50 or height < 50:
                        continue

                    img_bytes = base_image["image"]
                    ext = base_image.get("ext", "png")
                    img_filename = f"{uuid.uuid4()}.{ext}"
                    img_path = images_dir / img_filename

                    img_path.write_bytes(img_bytes)

                    images.append(ExtractedImage(
                        path=str(img_path),
                        source=file_path.name,
                        page=page_num + 1,
                    ))
                except Exception as e:
                    logger.warning("이미지 추출 실패 (page %d, xref %d): %s", page_num + 1, xref, e)

            # 테이블 추출
            tables = []
            try:
                page_tables = page.find_tables()
                for table in page_tables:
                    md = _table_to_markdown(table)
                    if md:
                        tables.append(md)
            except Exception as e:
                logger.warning("테이블 추출 실패 (page %d): %s", page_num + 1, e)

            # 빈 페이지 건너뜀
            if len(text) < 20 and not images and not tables:
                continue

            documents.append(Document(
                text=text,
                metadata={
                    "source": file_path.name,
                    "page": page_num + 1,
                    "type": "pdf",
                },
                images=images,
                tables=tables,
            ))
    finally:
        doc.close()

    logger.info("PDF 추출: %s → %d 페이지, %d 이미지, %d 테이블",
                file_path.name, len(documents),
                sum(len(d.images) for d in documents),
                sum(len(d.tables) for d in documents))
    return documents


def extract_txt(file_path: Path) -> list[Document]:
    file_path = Path(file_path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = file_path.read_text(encoding="cp949")

    if not text.strip():
        return []

    return [Document(
        text=text,
        metadata={"source": file_path.name, "page": None, "type": "txt"},
    )]


def extract_word_fallback(file_path: Path) -> list[Document]:
    from docx import Document as DocxDocument
    docx_doc = DocxDocument(str(file_path))
    paragraphs = [p.text for p in docx_doc.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs)

    if not text.strip():
        return []

    return [Document(
        text=text,
        metadata={"source": file_path.name, "page": None, "type": "docx"},
    )]


def extract_file(file_path: Path, images_dir: Path, config) -> list[Document]:
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return extract_pdf(file_path, images_dir)
    elif suffix in (".docx", ".doc"):
        from src.ingest.converter import convert_to_pdf, is_convertible
        try:
            pdf_path = convert_to_pdf(file_path, images_dir / "_converted", config.LIBREOFFICE_PATH)
            return extract_pdf(pdf_path, images_dir)
        except FileNotFoundError:
            logger.warning("LibreOffice 미설치. python-docx 폴백 사용: %s", file_path.name)
            return extract_word_fallback(file_path)
    elif suffix == ".txt":
        return extract_txt(file_path)
    else:
        raise ValueError(f"지원하지 않는 파일 형식: {suffix}")


def extract_directory(
    dir_path: Path,
    images_dir: Path,
    config,
    extensions: tuple = (".pdf", ".docx", ".doc", ".txt"),
) -> list[Document]:
    dir_path = Path(dir_path)
    all_docs = []
    for ext in extensions:
        for f in sorted(dir_path.rglob(f"*{ext}")):
            try:
                docs = extract_file(f, images_dir, config)
                all_docs.extend(docs)
            except Exception as e:
                logger.error("파일 추출 실패: %s — %s", f, e)
    return all_docs


def _table_to_markdown(table) -> str:
    try:
        rows = table.extract()
        if not rows or len(rows) < 1:
            return ""

        # 헤더
        header = rows[0]
        cols = [str(c) if c else "" for c in header]
        lines = ["| " + " | ".join(cols) + " |"]
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")

        # 데이터
        for row in rows[1:]:
            cells = [str(c) if c else "" for c in row]
            # 컬럼 수 맞추기
            while len(cells) < len(cols):
                cells.append("")
            lines.append("| " + " | ".join(cells[:len(cols)]) + " |")

        return "\n".join(lines)
    except Exception:
        return ""
