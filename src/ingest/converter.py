import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

CONVERTIBLE_EXTENSIONS = {".docx", ".doc", ".pptx", ".ppt"}


def is_convertible(file_path: Path) -> bool:
    return file_path.suffix.lower() in CONVERTIBLE_EXTENSIONS


def convert_to_pdf(
    file_path: Path,
    output_dir: Path,
    libreoffice_path: str = "soffice",
) -> Path:
    file_path = Path(file_path)
    output_dir = Path(output_dir)

    if file_path.suffix.lower() == ".pdf":
        return file_path

    if not file_path.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(
            [
                libreoffice_path,
                "--headless",
                "--convert-to", "pdf",
                "--outdir", str(output_dir),
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
    except FileNotFoundError:
        raise FileNotFoundError(
            f"LibreOffice를 찾을 수 없습니다: '{libreoffice_path}'. "
            f"LibreOffice를 설치하거나 LIBREOFFICE_PATH를 설정하세요."
        )

    pdf_path = output_dir / (file_path.stem + ".pdf")
    if not pdf_path.exists():
        raise RuntimeError(f"PDF 변환 실패: {file_path}")

    logger.info("변환 완료: %s → %s", file_path.name, pdf_path.name)
    return pdf_path
